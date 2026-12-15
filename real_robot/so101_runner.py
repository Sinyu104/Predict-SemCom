"""
real_robot/so101_runner.py  —  Real SO-101 analogue of isaac_sim/vla_runner.py.

Runs a trained Pi0-FAST policy on the physical SO-101 arm:

    SO101Follower (serial + 2 cameras)
        -> framed-JSON TCP -> vla_server.py (Pi0-FAST)   [direct, default]
        -> action chunk    -> SO101Follower.send_action()

The same wire protocol is spoken by semcom_server.py, so inserting the SemCom
pipeline later is purely a --server_port change:

    direct  :  runner ------------------> vla_server.py      (default 5555)
    semcom  :  runner -> semcom_server -> vla_server.py      (5556 -> 5557)

No ROS anywhere.  isaac_sim/collector_runner.py routes through ROS2 only
because Isaac Sim's embedded Python cannot host rclpy; vla_server.py itself
imports no ROS and binds a plain TCP socket.

Differences from vla_runner.py that are deliberate, not oversights
------------------------------------------------------------------
* No scene: episodes are reset by a human, success is judged by a human.
  There is no scripted oracle, so no --compare_scripted / scripted --dagger.
  The human is the expert instead: --leader_port COM5 enables HG-DAgger takeovers
  with the leader arm (T during an episode; see HumanTakeover), recorded as a
  LeRobot dataset with the same features as the v1-v3 demos.
* Action space is SO-101's 6 DoF (5 joints + gripper) in lerobot's native
  units: degrees for the joints, 0-100 for the gripper.  It is NOT Franka's
  7-vector and NOT normalised to [-1, 1].  Nothing here zeroes dims 3:6.
* An error reply is never applied to the arm.  Both servers return a
  Franka-shaped zero vector on failure, and in SO-101 degree space "all zeros"
  is a real pose the arm would snap to -- not a no-op.  We hold position.

CAMERA MAPPING -- read before changing
--------------------------------------
The server's second image field is named `jpeg_b64_wrist`, but for THIS dataset
that name is misleading.  convert_to_pi0_hdf5.py built the training file as:

    observations_cam1  <- wrist camera   (--cam1_index, lerobot camera index 0)
    observations_cam2  <- top camera     (--cam2_index, lerobot camera index 1)

and vla_server maps  jpeg_b64 -> cam1  and  jpeg_b64_wrist -> cam2.  Therefore:

    jpeg_b64        MUST carry the WRIST camera
    jpeg_b64_wrist  MUST carry the TOP camera

The field names are just labels; what matters is that this mapping is identical
to training.  Swapping them silently feeds the policy transposed views.

Usage
-----
    python real_robot/so101_runner.py \
        --server_host 192.168.1.50 --server_port 5555 \
        --task pick_blue_cube --episodes 5

HG-DAgger (human takeover with the leader arm, recorded for fine-tuning):

    python real_robot/so101_runner.py ... --leader_port COM5 --dagger_dataset dagger_blue_r1
"""

import argparse
import base64
import csv
import io
import json
import logging
import os
import socket
import sys
import threading
import time

import numpy as np
from PIL import Image

try:
    import msvcrt            # Windows console key polling (right arrow = task finished)
except ImportError:          # not Windows: the key is unavailable, episodes end by max_steps/Ctrl-C
    msvcrt = None

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

# Action vector order.  Must match the `action` feature order the policy was
# fine-tuned on (meta/info.json of the recording dataset).  Declared explicitly
# rather than relying on dict iteration order.
MOTOR_ORDER = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
ACTION_DIM = len(MOTOR_ORDER)


# ========================================================================== #
#  Framed-JSON TCP client                                                     #
# ========================================================================== #

class PolicyTCPClient:
    """
    Persistent TCP client for vla_server.py / semcom_server.py.
    Wire format: 4-byte big-endian length prefix + JSON payload.

    Request : {seq, episode, jpeg_b64, jpeg_b64_wrist, instruction, unnorm_key, state, pose}
    Reply   : {seq, action, status[, exec_horizon][, message]
               [, pred_b64, recon_b64, tx_symbols, cbr, uncoded]}   (semcom_server --demo_feedback, display only)

    `pose` = the joint readings (same units / order as `state`) of every control step since
    the previous request: 1 row on the episode's first request, then one row per executed
    step of the last chunk (15), the last row being `state`.  vla_server ignores it;
    semcom_server's world model is driven by it.

    `episode` is ignored by vla_server but drives semcom_server's per-episode
    Ctrl-World history reset, so it is always sent.

    `exec_horizon` is absent from vla_server replies (execute the whole chunk)
    and is the chunk length from semcom_server in wz2cam mode (the whole chunk runs
    before the next request; older semcom modes sent 1).
    """

    def __init__(self, host: str, port: int, jpeg_quality: int = 85,
                 timeout_s: float = 30.0, temperature: float | None = None):
        self.jpeg_quality = jpeg_quality
        self.temperature = temperature
        self._seq = 0
        self.episode = 0
        # Uplink accounting for the last request (bits).  jpeg = raw JPEG bytes of the
        # camera images (the source-coded observation); msg = the whole framed TCP message
        # (base64 + JSON + state + 4-byte header).  server_tx_bits = what the server reports
        # actually went over its simulated channel (semcom_server), None when not reported.
        self.last_jpeg_bits = 0
        self.last_msg_bits = 0
        self.last_server_tx_bits = None
        # semcom_server --demo_feedback (display only): decoded predicted / reconstructed frames and the
        # channel symbols this request used.  None when the server does not send them (vla_server).
        self.last_demo = None          # {"pred": {"wrist", "top"} RGB, "recon": {...}} (224x224)
        self.last_tx_symbols = None
        self.last_cbr = None
        self.last_uncoded = None
        self.between_jpeg_bits = 0     # uplink of the in-between frames (--between_frames), accumulated
        self.between_msg_bits = 0
        print(f"[SO101Runner] Connecting to policy server at {host}:{port} ...")
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(timeout_s)
        self.sock.connect((host, port))
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("[SO101Runner] Connected.")

    # -- framing ---------------------------------------------------------- #

    def _recv_all(self, n: int) -> bytes:
        chunks, got = [], 0
        while got < n:
            c = self.sock.recv(min(65536, n - got))
            if not c:
                raise ConnectionError("policy server disconnected")
            chunks.append(c)
            got += len(c)
        return b"".join(chunks)

    def _encode(self, rgb: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=self.jpeg_quality)
        self.last_jpeg_bits += 8 * buf.tell()
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    # -- public ----------------------------------------------------------- #

    def new_episode(self):
        """Advance the episode counter (resets semcom_server's world-model history)."""
        self.episode += 1

    def request_action(self, cam_main_rgb: np.ndarray, cam_aux_rgb: np.ndarray | None,
                       instruction: str,
                       state: list[float] | None = None,
                       pose: list[list[float]] | None = None) -> tuple[np.ndarray | None, int | None, str]:
        """
        cam_main_rgb -> jpeg_b64        (training observations_cam1 == wrist)
        cam_aux_rgb  -> jpeg_b64_wrist  (training observations_cam2 == top)
        state        -> state           (6 raw joint readings in degrees, MOTOR_ORDER,
                                         read at the same moment as the images; the server
                                         normalises/discretises, so nothing is done here)

        Returns (actions, exec_horizon, status).
        `actions` is (N, ACTION_DIM) on success, or None when the server
        reported an error -- the caller must then hold position.
        `exec_horizon` is None when the server did not specify one.
        """
        self._seq += 1
        self.last_jpeg_bits = 0          # _encode() adds each camera's JPEG size
        req = {
            "seq": self._seq,
            "episode": self.episode,
            "jpeg_b64": self._encode(cam_main_rgb),
            "instruction": instruction,
            "unnorm_key": "so101",
        }
        if state is not None:
            req["state"] = [float(v) for v in state]
        if pose:
            req["pose"] = [[float(v) for v in row] for row in pose]
        if self.temperature is not None:
            req["temperature"] = self.temperature
        if cam_aux_rgb is not None:
            req["jpeg_b64_wrist"] = self._encode(cam_aux_rgb)

        payload = json.dumps(req).encode()
        self.last_msg_bits = 8 * (len(payload) + 4)
        self.sock.sendall(len(payload).to_bytes(4, "big") + payload)

        n = int.from_bytes(self._recv_all(4), "big")
        reply = json.loads(self._recv_all(n))

        if reply.get("status") != "ok":
            return None, None, str(reply.get("message", "unknown error"))

        actions = np.asarray(reply["action"], dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[np.newaxis, :]

        if actions.ndim != 2 or actions.shape[-1] != ACTION_DIM:
            # Most likely a Franka-shaped fallback ([[0.0]*7]) or a server still
            # configured for the 7-DoF policy.  Never push this to the arm.
            return None, None, (
                f"expected action dim {ACTION_DIM}, got shape {actions.shape} "
                f"-- server may still be configured for the 7-DoF Franka policy"
            )

        # semcom_server may report the channel bits it actually sent for this request
        tx = reply.get("tx_bits")
        self.last_server_tx_bits = int(tx) if tx is not None else None
        self._read_demo(reply)

        horizon = reply.get("exec_horizon")
        return actions, (int(horizon) if horizon is not None else None), "ok"

    def send_between(self, step: int, cam_main_rgb: np.ndarray, cam_aux_rgb: np.ndarray) -> str:
        """In-between frame for semcom_server --code_history (--between_frames): the camera images at
        `step` control steps after the server's history anchor (5 and 10 of each 15-step chunk).  The
        server stores them and codes them with the next request's frame, so the world model's history
        is the reconstructed real frames instead of its own predictions.  Returns the server's status.
        Same keys as the server's other image inputs: "1" = wrist (jpeg_b64), "2" = top (jpeg_b64_wrist)."""
        self._seq += 1
        bits0 = self.last_jpeg_bits
        req = {"seq": self._seq, "type": "between", "episode": self.episode, "step": int(step),
               "images_b64": {"1": self._encode(cam_main_rgb), "2": self._encode(cam_aux_rgb)}}
        self.between_jpeg_bits += self.last_jpeg_bits - bits0
        self.last_jpeg_bits = bits0
        payload = json.dumps(req).encode()
        self.between_msg_bits += 8 * (len(payload) + 4)
        self.sock.sendall(len(payload).to_bytes(4, "big") + payload)
        reply = json.loads(self._recv_all(int.from_bytes(self._recv_all(4), "big")))
        return str(reply.get("message", reply.get("status", "")))

    @staticmethod
    def _decode_imgs(d) -> dict | None:
        if not isinstance(d, dict) or not d:
            return None
        return {k: np.array(Image.open(io.BytesIO(base64.b64decode(v))).convert("RGB"), dtype=np.uint8)
                for k, v in d.items()}

    def _read_demo(self, reply: dict) -> None:
        """Display-only fields of semcom_server --demo_feedback.  Never used for control."""
        try:
            sym = reply.get("tx_symbols")
            self.last_tx_symbols = int(sym) if sym is not None else None
            self.last_cbr = float(reply["cbr"]) if reply.get("cbr") is not None else None
            self.last_uncoded = bool(reply["uncoded"]) if "uncoded" in reply else None
            pred, recon = self._decode_imgs(reply.get("pred_b64")), self._decode_imgs(reply.get("recon_b64"))
            self.last_demo = {"pred": pred, "recon": recon} if (pred or recon) else None
        except Exception as e:        # display only: a bad field must never stop the arm loop
            print(f"[SO101Runner] demo fields ignored: {e}")
            self.last_demo = None

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


# ========================================================================== #
#  Robot helpers                                                              #
# ========================================================================== #

def build_robot(args) -> SO101Follower:
    cameras = {
        "main": OpenCVCameraConfig(index_or_path=args.cam_main_index,
                                   width=args.width, height=args.height, fps=args.fps),
        "aux": OpenCVCameraConfig(index_or_path=args.cam_aux_index,
                                  width=args.width, height=args.height, fps=args.fps),
    }
    cfg = SO101FollowerConfig(
        port=args.robot_port,
        id=args.robot_id,
        cameras=cameras,
        # Per-step clamp on |goal - present|, same units as the action vector.
        # Sized from the recorded demonstrations: the largest per-step motion in
        # any of the 20 episodes was 3.9 (joints, deg) / 5.4 (gripper), so this
        # leaves ~2x headroom while cutting a runaway command to 8 per step.
        max_relative_target=args.max_relative_target,
    )
    return SO101Follower(cfg)


def parse_p_gains(specs: list[str]) -> dict[str, int]:
    gains = {}
    for spec in specs:
        name, _, val = spec.partition("=")
        if name not in MOTOR_ORDER or not val.isdigit():
            raise SystemExit(f"--p_gain expects <motor>=<int> with motor in {MOTOR_ORDER}, got {spec!r}")
        gains[name] = int(val)
    return gains


def apply_p_gains(robot: SO101Follower, specs: list[str]) -> None:
    """
    Per-joint P_Coefficient overrides, e.g. ["shoulder_lift=32"].

    lerobot's configure() (run inside connect()) sets every motor to P=16.  At that gain
    shoulder_lift cannot lift the outstretched arm: commanded 16.5, it stalled at 24.4 and
    never descended onto the cube (joint_track_test.py: -8 deg target -> +5.3 deg error at
    P=16, +2.1 at P=32).  Written right after connect, with torque briefly off as the
    servo requires; the gain then persists across the torque toggles between episodes.
    """
    gains = parse_p_gains(specs)
    if not gains:
        return
    with robot.bus.torque_disabled(list(gains)):      # only the joints being changed go limp, for milliseconds
        for name, val in gains.items():
            robot.bus.write("P_Coefficient", name, val)
    got = {n: robot.bus.read("P_Coefficient", n, normalize=False) for n in gains}
    print(f"[SO101Runner] P_Coefficient overrides: {got} (others stay at lerobot's default)")


def to_action_dict(vec: np.ndarray) -> dict[str, float]:
    return {f"{name}.pos": float(vec[i]) for i, name in enumerate(MOTOR_ORDER)}


class FinishKey:
    """
    Background console-key listener while an episode runs.

        RIGHT ARROW  -> `pressed`  the task is finished, end the episode
        S            -> `skip` (+ `pressed`)  end the episode now WITHOUT judging it: it is
                        left out of the success rate (e.g. DAgger collection, once the
                        rest of the episode is obvious and only costs time)
        T or SPACE   -> `toggle`   HG-DAgger: take over with the leader arm / hand back
        X            -> `discard`  HG-DAgger: hand back and throw the takeover away

    Polls the console (never blocks, so input() prompts keep working afterwards).  On
    Windows an arrow key arrives as two characters: a prefix (chr 0 or chr 224) and then
    'M' for right.  The --show window forwards the same keys (see Preview.show).
    """

    def __init__(self):
        self.pressed = threading.Event()
        self.skip = threading.Event()
        self.toggle = threading.Event()
        self.discard = threading.Event()
        self._stop = threading.Event()
        self._thread = None

    @property
    def available(self) -> bool:
        return msvcrt is not None

    def start(self):
        self.pressed.clear()
        self.skip.clear()
        self.toggle.clear()
        self.discard.clear()
        self._stop.clear()
        if not self.available:
            return
        while msvcrt.kbhit():          # drop stale keys, e.g. the ENTER that started this episode
            msvcrt.getwch()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in (chr(0), chr(224)):
                    if msvcrt.getwch() == "M":
                        self.pressed.set()
                elif ch in ("t", "T", " "):
                    self.toggle.set()
                elif ch in ("x", "X"):
                    self.discard.set()
                elif ch in ("s", "S"):
                    self.skip_episode()
            else:
                time.sleep(0.02)

    def skip_episode(self):
        self.skip.set()
        self.pressed.set()      # every loop already ends on `pressed`; `skip` changes the verdict

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class _Tee:
    """Write to the console AND the run's console.log (prompts and warnings included)."""

    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, data):
        self.stream.write(data)
        try:
            self.fh.write(data)
            self.fh.flush()
        except ValueError:          # log file already closed at interpreter exit
            pass
        return len(data)

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return self.stream.isatty()

    def __getattr__(self, name):
        return getattr(self.stream, name)


class RunLog:
    """
    Everything one runner invocation produced, in  <log_dir>/<date>_<time>_p<port>/ :

        args.json       the exact command-line settings (gains, blend, chunking, server, ...)
        console.log     everything printed, including lerobot clamp warnings and prompts
        requests.jsonl  one line per server request: episode, step, time, latency, state,
                        the full returned chunk, how many steps were executed, the blended
                        commands actually sent, and the uplink bits
        episodes.csv    one row per episode: steps, requests, Hz, latency, bits, success,
                        and the video file when --record is on
    """

    def __init__(self, log_dir: str | None, args):
        self.enabled = bool(log_dir)
        self.dir = None
        self._req = self._ep = self._ep_writer = None
        if not self.enabled:
            return
        self.dir = os.path.join(log_dir, f"{time.strftime('%Y%m%d_%H%M%S')}_p{args.server_port}")
        os.makedirs(self.dir, exist_ok=True)
        with open(os.path.join(self.dir, "args.json"), "w") as f:
            json.dump(vars(args) | {"argv": sys.argv}, f, indent=2)
        self._console = open(os.path.join(self.dir, "console.log"), "a", encoding="utf-8")
        orig_out, orig_err = sys.stdout, sys.stderr
        sys.stdout = _Tee(orig_out, self._console)
        sys.stderr = _Tee(orig_err, self._console)
        # Handlers created before the swap still point at the old streams.  The root handler
        # (lerobot's clamp warnings propagate to it) holds the raw sys.__stderr__, which is
        # not the same object as sys.stderr when colorama has wrapped it.
        old = (orig_out, orig_err, sys.__stdout__, sys.__stderr__)
        for h in logging.getLogger().handlers:
            if isinstance(h, logging.StreamHandler) and any(h.stream is o for o in old):
                h.setStream(sys.stderr)
        self._req = open(os.path.join(self.dir, "requests.jsonl"), "a", encoding="utf-8")
        print(f"[SO101Runner] Logging this run to {self.dir}")

    def request(self, rec: dict) -> None:
        if self._req:
            self._req.write(json.dumps(rec) + "\n")
            self._req.flush()

    def episode(self, rec: dict) -> None:
        if not self.enabled:
            return
        path = os.path.join(self.dir, "episodes.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rec))
            if new:
                w.writeheader()
            w.writerow(rec)

    def close(self) -> None:
        if self._req:
            self._req.close()
            self._req = None


class Preview:
    """
    Live window of what the policy sees (--show): WRIST | TOP side by side, with
    episode / step / latency / bits overlaid.  Uses the runner's own frames, because
    the runner holds both cameras and a second program cannot open them.

    Refreshed on every request (the frames actually sent) and on every executed
    step (a fresh async camera read), so the arm can be watched moving.  The window
    freezes during the ~1.8 s server wait and at ENTER prompts.

    --record DIR writes exactly what the window shows (overlay included) to one MP4
    per episode, works with or without --show.  The video is REAL TIME: frames are
    written on a fixed 30 fps clock and the last image is repeated to fill gaps, so
    the ~1.8 s server waits appear as pauses, as they did on the arm.

    The RIGHT ARROW, S (skip) and the takeover keys T / SPACE / X also work while the window
    has focus (the console listener only sees keys when the console is focused).
    """
    RIGHT_ARROW = 2555904          # cv2.waitKeyEx code on Windows

    def __init__(self, show: bool, scale: float = 0.6, record_dir: str | None = None,
                 record_fps: float = 30.0, tag: str = ""):
        self.show_window = show
        self.record_dir = record_dir
        self.enabled = show or bool(record_dir)
        self.scale = scale
        self.fps = record_fps
        self.tag = tag
        self.status_fn = None      # -> str drawn as a third line (run score: success / DAgger)
        self.demo = None           # semcom_server demo frames: {"pred": {wrist, top}, "recon": {...}} -> extra rows
        self.name = "SO-101: wrist (jpeg_b64) | top (jpeg_b64_wrist)"
        self.writer = None
        self.last_img = None
        self.t0 = None
        self.n_written = 0
        self.path = None
        if self.enabled:
            import cv2
            self.cv2 = cv2
        if show:
            self.cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
        if record_dir:
            os.makedirs(record_dir, exist_ok=True)

    # -- recording ------------------------------------------------------------ #

    def start_episode(self, ep_idx: int) -> None:
        if not self.record_dir:
            return
        self.end_episode()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        tag = f"_{self.tag}" if self.tag else ""
        self.path = os.path.join(self.record_dir, f"{stamp}{tag}_ep{ep_idx:02d}.mp4")
        self.writer, self.last_img, self.t0, self.n_written = None, None, None, 0

    def _record(self, img) -> None:
        if not self.record_dir or self.path is None:
            return
        cv2 = self.cv2
        if self.writer is None:                      # open lazily: frame size known now
            h, w = img.shape[:2]
            self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.fps, (w, h))
            if not self.writer.isOpened():
                print(f"[SO101Runner] recording disabled: cannot open {self.path}")
                self.record_dir = None
                return
            self.t0 = time.perf_counter()
        # Fill the time since the previous frame with that frame (real-time playback),
        # then write the new one.
        due = int((time.perf_counter() - self.t0) * self.fps)
        while self.last_img is not None and self.n_written < due:
            self.writer.write(self.last_img)
            self.n_written += 1
        self.writer.write(img)
        self.n_written += 1
        self.last_img = img

    def end_episode(self) -> None:
        if self.writer is not None:
            if self.last_img is not None:            # cover the time up to the episode end
                due = int((time.perf_counter() - self.t0) * self.fps)
                while self.n_written < due:
                    self.writer.write(self.last_img)
                    self.n_written += 1
            self.writer.release()
            print(f"[SO101Runner] recorded {self.n_written / self.fps:.1f} s -> {self.path}")
        self.writer, self.last_img = None, None

    # -- display -------------------------------------------------------------- #

    def show(self, wrist, top, text: str, finish=None, sub: str = "") -> None:
        if not self.enabled:
            return
        cv2 = self.cv2
        try:
            views = [wrist] + ([top] if top is not None else [])
            h = min(v.shape[0] for v in views)
            views = [v if v.shape[0] == h else cv2.resize(v, (int(v.shape[1] * h / v.shape[0]), h))
                     for v in views]
            row = np.concatenate(views, axis=1)
            rows = [row]
            # semcom_server demo rows (display only): the world model's predicted frame and what the
            # policy received (prediction corrected over the channel), each stretched to the camera
            # row's layout so the three rows line up view by view.
            for key, label in (("pred", "predicted (world model)"), ("recon", "received (sent to the policy)")):
                d = (self.demo or {}).get(key)
                if not d:
                    continue
                cells = []
                for cam, v in (("wrist", wrist), ("top", top)):
                    if v is None:
                        continue
                    w_cell = int(v.shape[1] * h / v.shape[0])
                    cells.append(cv2.resize(d[cam], (w_cell, h)) if cam in d else np.zeros((h, w_cell, 3), np.uint8))
                r = np.ascontiguousarray(np.concatenate(cells, axis=1)[:, :row.shape[1]])
                cv2.putText(r, label, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(r, label, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
                rows.append(r)
            img = cv2.cvtColor(np.concatenate(rows, axis=0), cv2.COLOR_RGB2BGR)
            if self.scale != 1.0:
                interp = cv2.INTER_AREA if self.scale < 1.0 else cv2.INTER_LINEAR   # AREA: sharp downscale
                img = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=interp)
            # Overlay text, drawn AFTER the resize so it stays crisp at any --show_scale.  A dark
            # semi-transparent band behind the lines keeps them readable on any background
            # (instead of a thick black outline, which smudged at this font size).
            status = self.status_fn() if self.status_fn else ""
            lines = [(t, s, c) for t, s, c in ((text, 0.6, (0, 255, 0)),          # BGR colours
                                               (sub, 0.5, (0, 255, 255)),
                                               (status, 0.5, (0, 165, 255))) if t]
            font = cv2.FONT_HERSHEY_SIMPLEX
            if lines:
                pad, gap = 6, 8
                sizes = [cv2.getTextSize(t, font, s, 1)[0] for t, s, _ in lines]
                band_w = min(img.shape[1], max(w for w, _ in sizes) + 2 * pad)
                band_h = min(img.shape[0], sum(h for _, h in sizes) + gap * (len(lines) - 1) + 2 * pad + 4)
                roi = img[:band_h, :band_w]
                roi[:] = (roi * 0.4).astype(np.uint8)                              # 60 % darken
                y = pad
                for (t, s, c), (_, h) in zip(lines, sizes):
                    y += h
                    cv2.putText(img, t, (pad, y), font, s, c, 1, cv2.LINE_AA)
                    y += gap
            self._record(img)
            if self.show_window:
                cv2.imshow(self.name, img)
                key = cv2.waitKeyEx(1)
                if finish is not None:
                    if key == self.RIGHT_ARROW:
                        finish.pressed.set()
                    elif key in (ord("t"), ord("T"), ord(" ")):
                        finish.toggle.set()
                    elif key in (ord("x"), ord("X")):
                        finish.discard.set()
                    elif key in (ord("s"), ord("S")):
                        finish.skip_episode()
        except Exception as e:                 # a display problem must never stop the arm loop
            print(f"[SO101Runner] preview/recording disabled: {e}")
            self.enabled = False

    def show_live(self, robot, args, text: str, finish=None, sub: str = "") -> None:
        """Fresh frames between requests (during chunk execution)."""
        if not self.enabled:
            return
        try:
            wrist = robot.cameras["main"].async_read(timeout_ms=50)
            top = None if args.single_camera else robot.cameras["aux"].async_read(timeout_ms=50)
        except Exception:
            return                             # no new frame this tick; skip, never block
        self.show(wrist, top, text, finish, sub)

    def close(self):
        self.end_episode()
        if self.show_window:
            self.cv2.destroyAllWindows()


def hold_current_pose(robot: SO101Follower) -> None:
    """
    Turn torque back on WITHOUT the arm jumping.

    A Feetech servo drives to its stored Goal_Position the moment torque is enabled.
    After a hand reposition that register still holds the last command of the previous
    episode, so enabling torque directly would whip the arm back there.  Writing the
    present reading into Goal_Position first makes "hold here" the target.
    """
    present = robot.bus.sync_read("Present_Position")
    robot.bus.sync_write("Goal_Position", present)
    robot.bus.enable_torque()


def hold_current_pose_or_recover(robot: SO101Follower, p_gains: list[str]) -> None:
    """
    hold_current_pose(), but a latched Feetech fault (typically the gripper: "Overload error"
    after squeezing the cube) no longer kills the run.  The servo refuses Torque_Enable until
    it is power-cycled, so ask for that, re-write the motor settings, and try again.
    """
    while True:
        try:
            hold_current_pose(robot)
            return
        except RuntimeError as e:
            print(f"\n[SO101Runner] Could not re-enable torque: {str(e).splitlines()[0][:200]}")
            print("[SO101Runner] A motor latched a protection fault (an 'Overload error' on id 6 is "
                  "the gripper, from squeezing the cube).  It refuses torque until power-cycled.")
            print("[SO101Runner] SUPPORT THE ARM, unplug the arm's power supply for ~5 s, plug it "
                  "back in, put the arm in the start pose.")
            input("[SO101Runner] Then press ENTER to retry (Ctrl-C to quit) ...")
            try:
                reconfigure_motors(robot, p_gains)
            except RuntimeError as e2:
                print(f"[SO101Runner] Reconfigure failed: {str(e2).splitlines()[0][:200]}")


def reconfigure_motors(robot: SO101Follower, p_gains: list[str]) -> None:
    """
    Re-write what SO101Follower.configure() + --p_gain set, with torque left OFF.

    configure() itself re-enables torque on exit, which would make every servo jump to its
    stale Goal_Position; hold_current_pose() enables torque afterwards without a jump.
    """
    from lerobot.motors.feetech import OperatingMode
    cfg = robot.config
    robot.bus.disable_torque()
    robot.bus.configure_motors()
    for motor in robot.bus.motors:
        robot.bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
        robot.bus.write("P_Coefficient", motor, cfg.position_p_coefficient)
        robot.bus.write("I_Coefficient", motor, cfg.position_i_coefficient)
        robot.bus.write("D_Coefficient", motor, cfg.position_d_coefficient)
        if motor == "gripper":
            robot.bus.write("Max_Torque_Limit", motor, 500)
            robot.bus.write("Protection_Current", motor, 250)
            robot.bus.write("Overload_Torque", motor, 25)
    for name, val in parse_p_gains(p_gains).items():
        robot.bus.write("P_Coefficient", name, val)
    print("[SO101Runner] Motor settings re-written.")


def relax_gripper(robot: SO101Follower) -> None:
    """
    End of episode: set the gripper's target to where it IS.  If it closed on the cube it is
    stalled against it at full effort (target "closed", cube in the way); that sustained
    load is what latches the Overload fault.  Target == present removes the load at once
    without opening the gripper (the cube is not dropped from a height).
    """
    try:
        g = robot.bus.read("Present_Position", "gripper")
        robot.bus.write("Goal_Position", "gripper", g)
    except RuntimeError as e:
        print(f"[SO101Runner] WARNING: could not relax the gripper: {str(e).splitlines()[0][:200]}")


def release_torque(robot: SO101Follower) -> dict[str, str]:
    """
    Disable torque one motor at a time.  Returns {motor: reason} for motors that refused.

    A gripper left clamped under load can latch a Feetech "Overload" fault; that motor then
    refuses the write.  Releasing per motor means one stuck motor no longer stops the others.
    """
    failed = {}
    for name in MOTOR_ORDER:
        try:
            robot.bus.disable_torque(name, num_retry=3)
        except RuntimeError as e:
            failed[name] = str(e).splitlines()[0][:200]
    return failed


def reposition_arm(robot: SO101Follower, next_episode: int, p_gains: list[str]) -> None:
    """Between episodes: release torque so the arm can be moved by hand, then re-hold it."""
    print()
    print("[SO101Runner] Episode finished. SUPPORT THE ARM: torque is about to be released "
          "and it will go limp.")
    input("[SO101Runner] Press ENTER to release torque (Ctrl-C to quit) ...")
    failed = release_torque(robot)
    if failed:
        print("[SO101Runner] WARNING: these motors refused to release torque and stay stiff:")
        for name, why in failed.items():
            print(f"    {name}: {why}")
        print("[SO101Runner] An 'Overload error' is a latched fault (e.g. the gripper clamped "
              "on the cube). Power-cycle the arm to clear it; open the gripper before an "
              "episode ends so it is not left squeezing.")
    print("[SO101Runner] Torque released on the other motors. Move the arm to the start pose "
          "and reset the scene.")
    input(f"[SO101Runner] When ready for episode {next_episode}, press ENTER to re-enable "
          f"torque where the arm is now and start (Ctrl-C to quit) ...")
    hold_current_pose_or_recover(robot, p_gains)
    print("[SO101Runner] Torque re-enabled at the current pose.")


# ========================================================================== #
#  HG-DAgger: human takeover with the leader arm                              #
# ========================================================================== #

class HumanTakeover:
    """
    HG-DAgger with the SO-101 leader arm (--leader_port).

    While the policy runs, T (or SPACE) starts a takeover:

      1. The follower holds the target it was given last.
      2. Leader torque ON at the leader's present pose (no jump), then the leader is driven
         smoothly to the FOLLOWER's present pose, so leader and follower agree before the
         human touches anything (no jump at the hand-over either).
      3. "Hold the leader, press T": the leader keeps holding until the human has it.
      4. T -> leader torque OFF, the follower tracks the leader (the first --takeover_blend
         steps slide from the follower's held target to the leader, absorbing the small
         offset left by gravity on the leader).
      5. Every 30 Hz tick is recorded exactly like lerobot-record recorded v1-v3:
         observation.state = follower joints, action = LEADER joints (not the follower's
         reached pose), observation.images.wrist / .top = camera 0 / 1.
      6. T again -> hand back: the leader holds where it is (torque on, you can let go),
         the takeover is saved as one episode of the DAgger dataset and the policy resumes
         from the current state.  X = hand back and discard the takeover.

    The DAgger dataset has the same features as the v1-v3 recordings, so it can be merged
    with them for fine-tuning.  Which run/episode/step each saved episode came from is in
    requests.jsonl (lines with "event": "takeover").  Each takeover's two videos are encoded
    when it is saved, at the hand-back (a few seconds; the follower holds meanwhile).
    """

    def __init__(self, args, instruction: str, runlog: "RunLog"):
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
        self.args = args
        self.instruction = instruction
        self.runlog = runlog
        self.n_takeovers = 0
        self.n_saved = 0
        self.held = False          # leader torque on (holding a pose)

        self.leader = SO101Leader(SO101LeaderConfig(port=args.leader_port, id=args.leader_id))
        self.leader.connect(calibrate=False)          # configure() leaves leader torque OFF
        # RAM torque cap for the leader while it moves itself / holds: enough to carry its
        # own weight, gentle on a hand in the way.  Lost at power-off (EEPROM untouched).
        for m in MOTOR_ORDER:
            self.leader.bus.write("Torque_Limit", m, args.leader_torque_limit, normalize=False)
        print(f"[Takeover] Leader arm on {args.leader_port} (id {args.leader_id}), torque off, "
              f"Torque_Limit={args.leader_torque_limit}.")

        self.ds = None
        if args.dagger_dataset.lower() != "none":
            self.ds = self._open_dataset()

    # -- dataset ---------------------------------------------------------------- #

    def _open_dataset(self):
        from pathlib import Path
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        args = self.args
        name = args.dagger_dataset or f"dagger_{args.task}_{time.strftime('%Y%m%d_%H%M%S')}"
        root = Path(os.path.expanduser(args.dagger_root)) / name
        names = [f"{m}.pos" for m in MOTOR_ORDER]
        cam = {"dtype": "video", "shape": (args.height, args.width, 3),
               "names": ["height", "width", "channels"], "info": {"is_depth_map": False}}
        features = {
            "action": {"dtype": "float32", "shape": (ACTION_DIM,), "names": names},
            "observation.state": {"dtype": "float32", "shape": (ACTION_DIM,), "names": names},
            "observation.images.wrist": dict(cam),     # camera 0 == training wrist
            "observation.images.top": dict(cam),       # camera 1 == training top
        }
        # Videos are encoded at each save (batch_encoding_size=1).  Deferring them to the end
        # of the run trips a lerobot bug (batch encoding reads meta.episodes before the
        # buffered episode metadata is flushed).
        kw = dict(batch_encoding_size=1, image_writer_threads=8)
        if (root / "meta" / "info.json").exists():
            ds = LeRobotDataset.resume(f"local/{name}", root=root, **kw)
            print(f"[Takeover] Appending to DAgger dataset {root} "
                  f"({ds.meta.total_episodes} episodes already)")
        else:
            ds = LeRobotDataset.create(f"local/{name}", fps=args.fps, features=features, root=root,
                                       robot_type="so_follower", use_videos=True, **kw)
            print(f"[Takeover] Recording takeovers to new DAgger dataset {root}")
        self.root = root
        return ds

    # -- leader motion ------------------------------------------------------------ #

    def hold_leader(self) -> None:
        """Leader torque on at its present pose: it stays put when the human lets go."""
        bus = self.leader.bus
        bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))
        bus.enable_torque()
        self.held = True

    def release_leader(self) -> None:
        self.leader.bus.disable_torque()
        self.held = False

    def drive_leader_to(self, target: dict[str, float], robot, preview, finish, label: str) -> None:
        """Smoothly move the leader (torque on) from where it is to `target` (follower pose)."""
        args = self.args
        bus = self.leader.bus
        if not self.held:
            self.hold_leader()                        # torque on WITHOUT a jump
        start = bus.sync_read("Present_Position")
        dist = max(abs(target[m] - start[m]) for m in MOTOR_ORDER)
        dur = max(0.5, dist / args.leader_sync_speed)
        n = max(1, int(dur * 50))
        print(f"[Takeover] Moving the leader to the follower pose ({dist:.0f} deg max, {dur:.1f} s) "
              f"-- keep hands clear of the leader.")
        t0 = time.perf_counter()
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)                   # smoothstep: no velocity jump at either end
            bus.sync_write("Goal_Position",
                           {m: start[m] + s * (target[m] - start[m]) for m in MOTOR_ORDER})
            preview.show_live(robot, args, f"{label}: moving the leader to the follower pose", finish)
            dt = t0 + i * dur / n - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
        t_end = time.perf_counter() + 1.5            # settle
        while True:
            now = bus.sync_read("Present_Position")
            err = {m: now[m] - target[m] for m in MOTOR_ORDER}
            if max(abs(e) for e in err.values()) < 2.0 or time.perf_counter() > t_end:
                break
            time.sleep(0.05)
        print("[Takeover] Leader - follower after sync: "
              + "  ".join(f"{m}={e:+.1f}" for m, e in err.items()))

    # -- one takeover ------------------------------------------------------------- #

    def run(self, robot, ep_idx: int, step: int, finish: "FinishKey", preview: "Preview",
            last_cmd) -> dict | None:
        """Returns {"frames", "saved", "last_cmd"}, or None if cancelled before control."""
        args = self.args
        self.n_takeovers += 1
        label = f"ep {ep_idx} TAKEOVER {self.n_takeovers}"
        follower = robot.bus.sync_read("Present_Position")
        print(f"\n[Takeover] #{self.n_takeovers} at step {step}. Follower holds its pose.")
        self.drive_leader_to(follower, robot, preview, finish, label)

        finish.toggle.clear()
        finish.discard.clear()
        print("[Takeover] Leader matches the follower. HOLD the leader handle, then press T to "
              "take control (X = cancel, the policy continues).")
        while not finish.toggle.is_set():
            if finish.discard.is_set() or finish.pressed.is_set():
                finish.discard.clear()
                print("[Takeover] Cancelled before taking control; the leader keeps holding.")
                return None
            preview.show_live(robot, args, f"{label}: HOLD the leader, press T to take control",
                              finish, sub="X = cancel")
            time.sleep(0.03)
        finish.toggle.clear()

        self.release_leader()
        print("[Takeover] You have control.  T = hand back to the policy (save),  "
              "X = hand back (discard),  RIGHT ARROW = task finished (save),  "
              "S = skip the rest of the episode (save).")
        period = 1.0 / args.fps
        start_cmd = np.asarray(last_cmd if last_cmd is not None
                               else [follower[m] for m in MOTOR_ORDER], dtype=np.float32)
        nb = args.takeover_blend
        frames = 0
        discard = False
        t0 = time.perf_counter()
        try:
            while not (finish.toggle.is_set() or finish.discard.is_set() or finish.pressed.is_set()):
                t_tick = time.perf_counter()
                obs = robot.get_observation()           # same order as lerobot-record:
                lead = self.leader.get_action()         # observation, then teleop action, then send
                a = np.array([lead[f"{m}.pos"] for m in MOTOR_ORDER], dtype=np.float32)
                cmd = a
                if frames < nb:
                    alpha = (frames + 1) / (nb + 1)
                    cmd = (1.0 - alpha) * start_cmd + alpha * a
                sent = robot.send_action(to_action_dict(cmd))
                last_cmd = np.array([sent[f"{m}.pos"] for m in MOTOR_ORDER], dtype=np.float32)
                if self.ds is not None:
                    self.ds.add_frame({
                        "observation.state": np.asarray(read_state(obs), dtype=np.float32),
                        "action": a,                    # the human's command, as in v1-v3
                        "observation.images.wrist": obs["main"],
                        "observation.images.top": obs["aux"],
                        "task": self.instruction,
                    })
                frames += 1
                preview.show(obs["main"], obs["aux"],
                             f"{label}: HUMAN  {frames / args.fps:5.1f} s"
                             + ("  (recording)" if self.ds is not None else ""),
                             finish, sub="T = hand back (save)   X = discard   RIGHT = task done   S = skip ep")
                dt = time.perf_counter() - t_tick
                if dt < period:
                    time.sleep(period - dt)
            discard = finish.discard.is_set()
        except KeyboardInterrupt:
            discard = True
            raise
        finally:
            finish.toggle.clear()
            finish.discard.clear()
            try:
                self.hold_leader()
            except RuntimeError as e:
                print(f"[Takeover] WARNING: could not re-hold the leader: {str(e).splitlines()[0][:200]}")
            saved = self._finish_segment(ep_idx, step, frames, discard, time.perf_counter() - t0)
        print("[Takeover] Leader holds its pose (you can let go). Policy resumes.")
        return {"frames": frames, "saved": saved, "last_cmd": last_cmd}

    def _finish_segment(self, ep_idx, step, frames, discard, elapsed) -> bool:
        keep = (self.ds is not None and not discard and frames >= self.args.dagger_min_frames)
        ds_ep = None
        if self.ds is not None and self.ds.has_pending_frames():
            if keep:
                ds_ep = self.ds.meta.total_episodes
                print(f"[Takeover] Saving {frames} frames (encoding 2 videos) ...")
                # In-process encoding: a process pool would re-import this script on Windows.
                self.ds.save_episode(parallel_encoding=False)
                self.n_saved += 1
            else:
                self.ds.clear_episode_buffer()
        why = ("saved as DAgger episode %d" % ds_ep if keep else
               "not recorded" if self.ds is None else
               "discarded (X)" if discard else
               f"discarded (< {self.args.dagger_min_frames} frames)")
        print(f"[Takeover] {frames} frames ({elapsed:.1f} s) -> {why}")
        self.runlog.request({"event": "takeover", "episode": ep_idx, "step": step,
                             "takeover": self.n_takeovers, "frames": frames,
                             "seconds": round(elapsed, 2), "saved": keep,
                             "dagger_episode": ds_ep,
                             "dagger_dataset": str(self.root) if self.ds is not None else None})
        return keep

    # -- shutdown ----------------------------------------------------------------- #

    def close(self) -> None:
        if self.ds is not None:
            try:
                self.ds.finalize()
                if self.n_saved:
                    print(f"[Takeover] DAgger dataset: {self.root} "
                          f"({self.ds.meta.total_episodes} episodes in total)")
            except Exception as e:
                print(f"[Takeover] WARNING: finalizing the DAgger dataset failed: {e}")
        if self.held:
            try:
                input("[Takeover] SUPPORT THE LEADER ARM: its torque is about to be released. "
                      "Press ENTER ...")
            except (EOFError, KeyboardInterrupt):
                pass
        try:
            self.leader.disconnect()
        except Exception as e:
            print(f"[Takeover] WARNING: leader disconnect: {e}")


def read_state(obs: dict) -> list[float]:
    """Raw joint positions (degrees; gripper 0-100) in MOTOR_ORDER from one observation."""
    return [float(obs[f"{name}.pos"]) for name in MOTOR_ORDER]


def read_joints(robot: SO101Follower) -> list[float]:
    """Joint positions only (no camera read), the same bus read and units as get_observation()."""
    try:
        pos = robot.bus.sync_read("Present_Position")
        return [float(pos[name]) for name in MOTOR_ORDER]
    except Exception:
        return read_state(robot.get_observation())


def load_instruction(task: str, data_dir: str, override: str | None) -> str:
    if override:
        return override
    path = os.path.join(data_dir, task, "task.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"task.json not found at '{path}'. Pass --instruction explicitly "
            f"or check --data_dir."
        )
    with open(path) as f:
        return json.load(f)["instruction"]


# ========================================================================== #
#  Episode loop                                                               #
# ========================================================================== #

def run_episode(robot: SO101Follower, client: PolicyTCPClient, instruction: str,
                args, ep_idx: int, preview: "Preview", runlog: "RunLog",
                takeover: "HumanTakeover | None" = None) -> dict:
    client.new_episode()
    period = 1.0 / args.max_hz if args.max_hz > 0 else 0.0

    step = 0
    n_errors = 0
    lat_ms = []
    last_cmd = None   # last target actually sent; the arm is holding it while we wait for the server
    ep_jpeg_bits = ep_msg_bits = 0
    ep_server_bits = None
    ep_symbols, n_coded = 0, 0
    n_takeovers = human_frames = n_saved = 0
    # Joint readings of every executed step since the last request (sent as `pose`).  The world
    # model on semcom_server is driven by them; [] = the next request starts a new history there.
    pose_rows: list[list[float]] = []
    anchor_step = 0                  # runner step of the server's history anchor (a request sent with 1 pose row)
    preview.demo = None

    def bits_text() -> str:
        def kb(b):
            return f"{b / 1e3:.1f} kb"
        t = f"tx/req: jpeg {kb(client.last_jpeg_bits)}  msg {kb(client.last_msg_bits)}"
        if client.last_server_tx_bits is not None:
            t += f"  channel {kb(client.last_server_tx_bits)}"
        if client.last_uncoded:
            t += "  channel: first frame (uncoded)"
        elif client.last_tx_symbols is not None:
            t += f"  channel {client.last_tx_symbols} symbols (cbr {client.last_cbr:.4f})"
        t += f"   episode total: {ep_msg_bits / 1e6:.2f} Mb"
        return t
    t_start = time.perf_counter()

    print(f"\n[SO101Runner] --- episode {ep_idx} (server episode "
          f"{client.episode}) --- Ctrl-C to end early")
    finish = FinishKey()
    finish.start()
    if finish.available:
        print("[SO101Runner] Press the RIGHT ARROW key when the task is finished "
              "to end this episode, S to skip it (not counted)."
              + ("  T (or SPACE) = take over with the leader arm." if takeover else ""))

    def check_takeover() -> bool:
        """Handle a pending T press. True if a takeover actually ran."""
        nonlocal last_cmd, n_takeovers, human_frames, n_saved
        if not finish.toggle.is_set():
            return False
        finish.toggle.clear()
        if takeover is None:
            print("[SO101Runner] T ignored: start the runner with --leader_port COM5 for takeovers.")
            return False
        res = takeover.run(robot, ep_idx, step, finish, preview, last_cmd)
        if res is None:
            return False
        n_takeovers += 1
        human_frames += res["frames"]
        n_saved += int(res["saved"])
        last_cmd = res["last_cmd"]
        return True

    try:
        while step < args.max_steps and not finish.pressed.is_set():
            if check_takeover():
                continue                 # fresh observation and chunk from where the human left it
            obs = robot.get_observation()
            cam_main = obs["main"]
            cam_aux = None if args.single_camera else obs["aux"]
            state = read_state(obs)   # same get_observation() call as the images
            preview.show(cam_main, cam_aux,
                         f"ep {ep_idx}  step {step}  requesting...", finish,
                         sub=bits_text() if lat_ms else "")

            t_req = time.perf_counter()
            if not pose_rows:
                anchor_step = step       # 1 pose row: the server (re)starts its history at this frame
            actions, horizon, status = client.request_action(
                cam_main, cam_aux, instruction, state, pose=pose_rows + [state])
            pose_rows = []
            lat_ms.append((time.perf_counter() - t_req) * 1000)
            preview.demo = client.last_demo
            if client.last_tx_symbols is not None and not client.last_uncoded:
                ep_symbols += client.last_tx_symbols
                n_coded += 1
            ep_jpeg_bits += client.last_jpeg_bits
            ep_msg_bits += client.last_msg_bits
            if client.last_server_tx_bits is not None:
                ep_server_bits = (ep_server_bits or 0) + client.last_server_tx_bits

            req_rec = {"episode": ep_idx, "step": step,
                       "t": round(time.perf_counter() - t_start, 3),
                       "latency_ms": round(lat_ms[-1], 1), "status": status,
                       "state": [round(v, 3) for v in state],
                       "jpeg_bits": client.last_jpeg_bits, "msg_bits": client.last_msg_bits,
                       "server_tx_bits": client.last_server_tx_bits,
                       "tx_symbols": client.last_tx_symbols, "cbr": client.last_cbr,
                       "uncoded": client.last_uncoded}
            if actions is None:
                runlog.request(req_rec)
                # Hold position: the servers' zero-vector fallback is a real
                # pose on this arm, not a no-op.
                n_errors += 1
                print(f"  step {step:4d}  SERVER ERROR, holding position: {status}")
                if n_errors >= args.max_consecutive_errors:
                    print(f"[SO101Runner] {n_errors} consecutive errors, aborting episode.")
                    break
                continue
            n_errors = 0

            # No exec_horizon (vla_server) -> execute the whole chunk, which is
            # what makes remote inference viable.  semcom_server (wz2cam) sends the
            # chunk length; exec_horizon=1 (older semcom modes) -> one step per round
            # trip, so the control rate collapses to 1 / round-trip latency.
            n_exec = len(actions) if horizon is None else max(1, min(horizon, len(actions)))

            # Blend the chunk edge: over the first --blend_steps steps slide linearly from the
            # target the arm is holding (last command sent; the measured state on the first
            # chunk) into the new chunk, instead of stepping straight to actions[0], which is
            # often 4-14 deg away.  Blending from the held target rather than the measured
            # state avoids commanding the gravity-sagged position (which would let it sag more).
            # Off (0) by default so the no-blend baseline stays reproducible.
            cmds = actions[:n_exec].copy()
            nb = min(args.blend_steps, n_exec)
            if nb > 0:
                start = np.asarray(last_cmd if last_cmd is not None else state, dtype=np.float32)
                for k in range(nb):
                    alpha = (k + 1) / (nb + 1)
                    cmds[k] = (1.0 - alpha) * start + alpha * actions[k]

            req_rec.update({"chunk": np.round(actions, 3).tolist(), "n_exec": n_exec,
                            "blend_steps": nb, "cmds": np.round(cmds, 3).tolist()})
            runlog.request(req_rec)

            n_done = 0
            for k in range(n_exec):
                if step >= args.max_steps or finish.pressed.is_set() or finish.toggle.is_set():
                    break                # a T press drops the rest of the chunk
                t_tick = time.perf_counter()
                if k > 0:                # pose after step k-1 = observation of frame base+k, read before the next command
                    if args.between_frames and k % 5 == 0 and cam_aux is not None:
                        # frames 5 and 10 of the chunk for semcom_server --code_history; the joints come from the
                        # same observation as the images
                        bobs = robot.get_observation()
                        pose_rows.append(read_state(bobs))
                        try:
                            msg = client.send_between(step - anchor_step, bobs["main"], bobs["aux"])
                            if msg != "stored":
                                print(f"  step {step:4d}  in-between frame: {msg}")
                        except (OSError, ValueError) as e:
                            print(f"  step {step:4d}  in-between frame not sent: {e}")
                    else:
                        pose_rows.append(read_joints(robot))
                last_cmd = cmds[k]
                if not args.dry_run:
                    sent = robot.send_action(to_action_dict(cmds[k]))   # after the safety clamp
                    last_cmd = np.array([sent[f"{n}.pos"] for n in MOTOR_ORDER], dtype=np.float32)
                preview.show_live(robot, args,
                                  f"ep {ep_idx}  step {step + 1}  chunk {k + 1}/{n_exec}  "
                                  f"lat {lat_ms[-1]:.0f} ms", finish, sub=bits_text())
                step += 1
                n_done += 1
                if period:
                    dt = time.perf_counter() - t_tick
                    if dt < period:
                        time.sleep(period - dt)
            if n_done < n_exec:
                pose_rows = []           # chunk cut short (takeover / end): the server restarts its history

            if args.verbose:
                a  = ", ".join(f"{v:+7.2f}" for v in actions[0])
                st = ", ".join(f"{v:+7.2f}" for v in state)
                # How far the commanded targets are from where the arm is right now: ~0
                # means the policy is asking the arm to stay put (no visible motion).
                gap0   = np.abs(actions[0]  - np.asarray(state)).max()
                gapmax = np.abs(actions[:n_exec] - np.asarray(state)).max()
                print(f"  step {step:4d}  lat={lat_ms[-1]:6.1f}ms  "
                      f"chunk={len(actions)} exec={n_exec}  a0=[{a}]\n"
                      f"             state=[{st}]  max|a0-state|={gap0:5.1f}  "
                      f"max|chunk-state|={gapmax:5.1f}")

    except KeyboardInterrupt:
        print("\n[SO101Runner] Episode interrupted by user.")
    finally:
        finish.stop()
        if not args.dry_run:
            relax_gripper(robot)

    skipped = finish.skip.is_set()
    finished = finish.pressed.is_set() and not skipped
    if finished:
        print(f"[SO101Runner] RIGHT ARROW: task marked finished at step {step}.")
    elif skipped:
        print(f"[SO101Runner] S: episode skipped at step {step} (left out of the success rate).")

    elapsed = time.perf_counter() - t_start
    hz = step / elapsed if elapsed > 0 else 0.0
    mean_lat = float(np.mean(lat_ms)) if lat_ms else float("nan")
    print(f"[SO101Runner] episode {ep_idx}: {step} steps in {elapsed:.1f}s "
          f"({hz:.1f} Hz)  mean round-trip {mean_lat:.0f} ms  "
          f"({len(lat_ms)} requests)")
    nreq = max(len(lat_ms), 1)
    if n_takeovers:
        print(f"[SO101Runner] takeovers: {n_takeovers}, {human_frames / args.fps:.1f} s by the human, "
              f"{n_saved} saved to the DAgger dataset")
    print(f"[SO101Runner] uplink: {ep_msg_bits / 1e6:.2f} Mb total, "
          f"{ep_msg_bits / nreq / 1e3:.1f} kb/request (JPEG {ep_jpeg_bits / nreq / 1e3:.1f} kb/request)"
          + (f", channel {ep_server_bits / nreq / 1e3:.1f} kb/request" if ep_server_bits is not None else "")
          + (f", channel {ep_symbols / n_coded:.0f} symbols per coded request ({n_coded} coded)" if n_coded else ""))
    return {"steps": step, "hz": hz, "mean_latency_ms": mean_lat,
            "requests": len(lat_ms), "finished": finished, "skipped": skipped,
            "takeovers": n_takeovers, "human_frames": human_frames, "dagger_saved": n_saved,
            "kb_per_req": ep_msg_bits / nreq / 1e3, "jpeg_kb_per_req": ep_jpeg_bits / nreq / 1e3,
            "chan_kb_per_req": (ep_server_bits / nreq / 1e3) if ep_server_bits is not None else None,
            "symbols_per_coded_req": (ep_symbols / n_coded) if n_coded else None}


def main():
    args = parse_args()
    runlog = RunLog(args.log_dir, args)          # first, so console.log has everything
    instruction = load_instruction(args.task, args.data_dir, args.instruction)

    print(f"[SO101Runner] Instruction : {instruction!r}")
    print(f"[SO101Runner] Cameras     : jpeg_b64<-index {args.cam_main_index} "
          f"(must be WRIST), jpeg_b64_wrist<-index {args.cam_aux_index} "
          f"(must be TOP)")
    print(f"[SO101Runner] Safety clamp: max_relative_target="
          f"{args.max_relative_target}")
    print(f"[SO101Runner] Temperature : "
          f"{args.temperature if args.temperature is not None else 'server default'}")
    print(f"[SO101Runner] Chunk-edge blend: "
          f"{f'{args.blend_steps} steps' if args.blend_steps > 0 else 'off (baseline)'}")
    if args.dry_run:
        print("[SO101Runner] DRY RUN: actions are logged, never sent to the arm.")
        if args.leader_port:
            raise SystemExit("--leader_port (takeovers) cannot be combined with --dry_run")
    if args.leader_port and args.single_camera:
        raise SystemExit("--leader_port records both cameras; drop --single_camera")
    if args.single_camera:
        print("[SO101Runner] WARNING: --single_camera set. The policy was "
              "fine-tuned on two views; its output will be unreliable.")

    robot = build_robot(args)
    # calibrate=False: the calibration must stay exactly as it was during data
    # collection.  Re-running calibration shifts the frame the policy's actions
    # are expressed in and silently invalidates the model.
    robot.connect(calibrate=False)
    apply_p_gains(robot, args.p_gain)

    client = PolicyTCPClient(args.server_host, args.server_port,
                             jpeg_quality=args.jpeg_quality,
                             timeout_s=args.timeout_s,
                             temperature=args.temperature)

    preview = Preview(args.show, args.show_scale, record_dir=args.record,
                      tag=f"p{args.server_port}")
    takeover = None
    results = []
    try:
        if args.leader_port:
            takeover = HumanTakeover(args, instruction, runlog)

        def run_status() -> str:
            """Score of the episodes finished so far in this run (the current one not yet counted)."""
            judged = [r for r in results if not r["skipped"]]       # skipped: no verdict
            n, n_skip = len(judged), len(results) - len(judged)
            n_ok = sum(r["finished"] for r in judged)
            t = f"success {n_ok}/{n}" + (f" ({100 * n_ok / n:.0f}%)" if n else "")
            if n_skip:
                t += f"  skipped {n_skip}"
            if takeover is not None:
                n_auto = sum(r["finished"] and not r["takeovers"] for r in judged)
                t += f"   no-takeover {n_auto}/{n}"
                if takeover.ds is not None:
                    t += f"   DAgger eps {takeover.n_saved} ({takeover.ds.meta.total_episodes} total)"
                else:
                    t += f"   takeovers {takeover.n_takeovers} (not recorded)"
            return t
        preview.status_fn = run_status
        for ep in range(1, args.episodes + 1):
            if ep > 1 and not args.keep_torque:
                reposition_arm(robot, ep, args.p_gain)   # release torque -> move arm/scene -> re-hold
            elif ep > 1 or not args.no_prompt:
                input(f"\n[SO101Runner] Reset the scene for episode {ep}, "
                      f"then press ENTER (Ctrl-C to quit) ...")
            preview.start_episode(ep)
            try:
                results.append(run_episode(robot, client, instruction, args, ep, preview, runlog,
                                           takeover))
            finally:
                preview.end_episode()
            if len(results) == ep:
                runlog.episode({"episode": ep, **{k: (round(v, 3) if isinstance(v, float) else v)
                                                  for k, v in results[-1].items()},
                                "video": preview.path or ""})
                print(f"[SO101Runner] Run so far: {run_status()}")
    except KeyboardInterrupt:
        print("\n[SO101Runner] Stopped by user.")
    finally:
        preview.close()
        client.close()
        if takeover is not None:
            takeover.close()
        try:
            robot.disconnect()
            print("[SO101Runner] Robot disconnected (torque released).")
        except RuntimeError as e:
            print("[SO101Runner] WARNING: could not release torque cleanly on disconnect:")
            print(f"    {str(e).splitlines()[0][:200]}")
            print("[SO101Runner] Power-cycle the arm before the next run.")

    if results:
        print("\n" + "=" * 62)
        print(f"{'episode':>8}{'steps':>8}{'reqs':>8}{'Hz':>8}{'latency ms':>14}"
              f"{'kb/req':>9}{'jpeg kb':>9}{'takeovers':>11}{'finished':>10}")
        for i, r in enumerate(results, 1):
            print(f"{i:>8}{r['steps']:>8}{r['requests']:>8}"
                  f"{r['hz']:>8.1f}{r['mean_latency_ms']:>14.0f}"
                  f"{r['kb_per_req']:>9.1f}{r['jpeg_kb_per_req']:>9.1f}{r['takeovers']:>11}"
                  f"{'yes' if r['finished'] else 'skip' if r['skipped'] else 'no':>10}")
        judged = [r for r in results if not r["skipped"]]
        n_fin = sum(r["finished"] for r in judged)
        print(f"Marked finished with the right arrow: {n_fin}/{len(judged)}"
              + (f"  ({len(results) - len(judged)} skipped with S, not counted)"
                 if len(judged) < len(results) else ""))
        if takeover is not None:
            n_auto = sum(r["finished"] and not r["takeovers"] for r in judged)
            print(f"Finished WITHOUT any takeover (policy alone): {n_auto}/{len(judged)}")
    if runlog.enabled:
        print(f"[SO101Runner] Log: {runlog.dir}")
    runlog.close()


# ========================================================================== #
#  CLI                                                                        #
# ========================================================================== #

def parse_args():
    p = argparse.ArgumentParser(
        description="Run a Pi0-FAST policy on the real SO-101 over framed-JSON TCP")

    # Robot hardware
    p.add_argument("--robot_port", type=str, default="COM4",
                   help="Serial port of the SO-101 follower arm")
    p.add_argument("--robot_id", type=str, default="my_awesome_follower_arm",
                   help="Calibration id -- MUST match the one used for recording")
    p.add_argument("--cam_main_index", type=int, default=0,
                   help="Camera sent as jpeg_b64. For this dataset that is the "
                        "WRIST camera (training observations_cam1).")
    p.add_argument("--cam_aux_index", type=int, default=1,
                   help="Camera sent as jpeg_b64_wrist. For this dataset that is "
                        "the TOP camera (training observations_cam2).")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--single_camera", action="store_true",
                   help="Send only the main camera (debugging; policy expects two)")

    # Safety
    p.add_argument("--max_relative_target", type=float, default=8.0,
                   help="Per-step clamp on |goal - present|, in action units. "
                        "Demos peaked at 3.9 (joints) / 5.4 (gripper).")
    p.add_argument("--max_consecutive_errors", type=int, default=5)
    p.add_argument("--blend_steps", type=int, default=0,
                   help="Smooth each chunk edge: over the first N steps of a new chunk, slide "
                        "linearly from the currently held target into the chunk (0 = off, "
                        "the baseline). 5 = 1/6 s at 30 Hz.")
    p.add_argument("--p_gain", type=str, nargs="*", default=[],
                   help="Per-joint P_Coefficient overrides, e.g. --p_gain shoulder_lift=32 "
                        "(lerobot default is 16 for all joints; 16 is too soft for "
                        "shoulder_lift to lower the arm onto the cube).")

    # Policy server
    p.add_argument("--server_host", type=str, default="127.0.0.1")
    p.add_argument("--server_port", type=int, default=5555,
                   help="5555 = vla_server.py direct; point at semcom_server.py "
                        "to insert the SemCom pipeline later.")
    p.add_argument("--jpeg_quality", type=int, default=85)
    p.add_argument("--between_frames", action="store_true",
                   help="semcom_server --code_history only: also send the camera frames at steps 5 and 10 of "
                        "every chunk, so the world model's history is coded real frames, not its own "
                        "predictions.  Do NOT use with vla_server (it does not know these messages).")
    p.add_argument("--temperature", type=float, default=None,
                   help="Policy sampling temperature sent with every request (needs vla_server "
                        "with per-request temperature). Omit = server default (0 = greedy).")
    p.add_argument("--timeout_s", type=float, default=30.0)

    # Task / rollout
    p.add_argument("--task", type=str, default="pick_blue_cube")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--instruction", type=str, default=None,
                   help="Override the instruction from task.json")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=400,
                   help="Steps per episode (recorded demos averaged ~420)")
    p.add_argument("--max_hz", type=float, default=30.0,
                   help="Control rate cap; 0 disables pacing. Recording was 30 Hz.")
    p.add_argument("--keep_torque", action="store_true",
                   help="Keep torque on between episodes (old behaviour). By default torque is "
                        "released after each episode so the arm can be moved back by hand.")
    p.add_argument("--no_prompt", action="store_true",
                   help="Skip the ENTER prompt before the first episode")
    p.add_argument("--dry_run", action="store_true",
                   help="Query the policy and log its actions but never call "
                        "send_action -- the arm does not move. Use this to "
                        "inspect action values before trusting them.")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--show", action="store_true",
                   help="Live window of the wrist and top camera frames (what the policy sees). "
                        "RIGHT ARROW in that window also marks the task finished, S skips.")
    p.add_argument("--log_dir", type=str, default="outputs/so101_runs",
                   help="Save console.log, requests.jsonl (every chunk), episodes.csv and "
                        "args.json in a new folder per run here. '' disables.")
    p.add_argument("--record", type=str, default=None, metavar="DIR",
                   help="Save the preview (with overlay) as one real-time MP4 per episode in DIR, "
                        "e.g. outputs/so101_videos. Works with or without --show.")
    p.add_argument("--show_scale", type=float, default=0.6,
                   help="Size of the --show window relative to the camera resolution")

    # HG-DAgger
    p.add_argument("--leader_port", type=str, default=None,
                   help="Serial port of the SO-101 LEADER arm (e.g. COM5). Enables HG-DAgger "
                        "takeovers: T (or SPACE) during an episode hands control to the leader.")
    p.add_argument("--leader_id", type=str, default="my_awesome_leader_arm",
                   help="Leader calibration id -- the one used for recording v1-v3")
    p.add_argument("--leader_torque_limit", type=int, default=500,
                   help="Leader Torque_Limit (0-1000, RAM only) while it drives itself to the "
                        "follower pose and holds")
    p.add_argument("--leader_sync_speed", type=float, default=60.0,
                   help="Speed (deg/s) at which the leader is driven to the follower pose")
    p.add_argument("--takeover_blend", type=int, default=10,
                   help="Steps over which the follower slides from its held target to the leader "
                        "at the start of a takeover")
    p.add_argument("--dagger_dataset", type=str, default="",
                   help="LeRobot dataset name for the takeovers ('' = dagger_<task>_<time>; an "
                        "existing name is appended to; 'none' = do not record)")
    p.add_argument("--dagger_root", type=str, default="~/.cache/huggingface/lerobot/local",
                   help="Folder that holds the DAgger dataset (same place as v1-v3)")
    p.add_argument("--dagger_min_frames", type=int, default=15,
                   help="Takeovers shorter than this (one policy chunk) are not saved")

    return p.parse_args()


if __name__ == "__main__":
    main()
