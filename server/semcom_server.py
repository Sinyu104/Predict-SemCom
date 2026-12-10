"""
semcom_server.py  —  Online closed-loop evaluation of the Wyner-Ziv semantic
communication pipeline, with a policy in the loop.

Same TCP/ROS front end as openvla_server.py, but the received observation is
pushed through the SemCom pipeline before it reaches the policy:

    o_t  ->  [VAE encode]                      ->  z_t
    m = 1[||z_t - z_{t-1}||^2 > thr] ; code = ConvEnc(z_t*m) ; route k channels
             [Fading channel over first k ch]  ->  s~_t
    [z~_{t-6..t-1}], a_t -> [Ctrl-World DDIM]   ->  z_hat_t   (prior / side information)
    dropped channels <- prior mean mu_p(z_hat_t) ; rec = ConvDec(s~_t)
    g = m * 1[||rec - z_hat_t||^2 > recv_thr] ; z~_t = g*rec + (1-g)*z_hat_t
                            [VAE decode]       ->  x~_t
                            [Policy]           ->  a_hat_t  -> back to the robot

    This is the CURRENT conv Wyner-Ziv codec (experiments/stage2_twophase/conv_codec.py,
    ConvWZCodec) + a receiver-side disagreement composite.  There is NO refinement
    diffusion.  A legacy SemComSystem (refinement) checkpoint is still accepted as a
    fallback, auto-detected from the checkpoint's cfg["arch"].

Three processes, because the SemCom stack and OpenVLA cannot share a conda env:

    worldmodel   transformers 4.40.2 (OpenVLA pins it) + diffusers 0.35.2
                 -> diffusers needs EncoderDecoderCache (transformers >=4.42),
                    so ctrl_world_wrapper cannot import here
    predictor    transformers 4.57.6 + diffusers 0.38
                 -> Ctrl-World fine, OpenVLA will not load

    ros2_bridge.py   (py3.10, ROS2)      --TCP 5558-->
    semcom_server.py (predictor env)     --TCP 5557--> openvla_server.py (worldmodel)

Same split, same reason, as the existing rclpy/py3.12 bridge.  It also means the
policy is swappable (pi0-FAST, ACT, ...) without touching this file.

Unlike openvla_server.py this server is STATEFUL: Ctrl-World conditions on the
last `num_history` RECONSTRUCTED latents, so it keeps a per-episode buffer and
must be told when an episode starts.  The client sends an "episode" field in the
request JSON; when it changes, history is cleared.  A client that never sends
one gets a loud warning, because silently carrying history across a scene reset
conditions the predictor on frames from a different episode.

Modes (--mode), in increasing order of what is exercised:

    bypass      raw image straight to the policy.  Reproduces openvla_server.py
                exactly — the control for validating ROS plumbing, the episode
                state machine, and the reset protocol before any diffusion runs.
    vae         VAE encode -> decode only.  Isolates codec loss.
    predict     z_hat decoded straight to the policy.  Stage 1 ALONE, no Stage 2
                loaded at all.  Pair with --clean_history for the predictor's
                ceiling with drift removed.
    nochannel   conv codec with k=0 channels transmitted — every code channel is
                filled from the prior mu_p(z_hat), so the composite falls back to
                z_hat wherever it agrees.  The control for "did the channel help?".
    full        the complete pipeline (adaptive k routed by the change-cell count).
    wz2cam      TWO-CAMERA chunk-30 pipeline for PI0Fast (one request per 30-step action chunk):
                2-cam Ctrl-World (base|wrist latents concatenated along width, 4x28x56) predicts the
                6 frames of the next chunk from the previous chunk's output slots and the actions the
                policy just returned; one joint conv WZ codec sends the first --k_fixed channels of
                z_t*m over the channel (change mask vs the previous true latent), the receiver fills
                the rest with the prior mean and composites; both views go to the policy.  The first
                request of an episode is an uncoded anchor.  Needs --stage1_ckpt (2-cam) and a joint
                --stage2_ckpt (train_masked_alloc_wz.py --cam 0).

    dvst        BASELINE: DVST (baselines/dvst, Wang et al. JSAC 2023) on the same two-camera latents.  No
                Ctrl-World: the side information is the previous reconstructed frame.  Tx keeps a noise-free
                simulation of the receiver (its context), Rx keeps the actually-received reconstruction; the
                entropy model sets the per-cell channel use.  First request of an episode is intra-coded.
                Needs only --dvst_ckpt (train baselines/dvst/train.py on a 2-cam chunk-30 cache for PI0Fast).

Build up one mode at a time: each has a predictable expected result, so a
surprise localises immediately instead of being lost in the whole stack.

Usage
-----
  Terminal 1 — policy server (worldmodel env), unchanged:
    python server/openvla_server.py --serve --port 5557 \\
        --lora_path outputs/openvla_dagger_v2/checkpoint_epoch24

  Terminal 2 — this server (predictor env):
    # control run — should reproduce your OpenVLA-only success rate
    python server/semcom_server.py --mode bypass --port 5558

    # full pipeline at 10 dB
    python server/semcom_server.py --mode full --port 5558 \\
        --stage1_ckpt outputs/stage1_5cube_cam1_K8/stage1_best.pt \\
        --stage2_ckpt outputs/stage2_twophase_full/phase2.pt \\
        --snr_db 10 --channel rayleigh

  Terminal 3 — ROS bridge, pointed at THIS server instead of 5557:
    python3 server/ros2_bridge.py --host 127.0.0.1 --port 5558

Then run isaac_sim/vla_runner.py on the Windows side exactly as before.
"""

import argparse
import base64
import io
import json
import os
import pathlib
import socket
import sys
import time
from collections import deque

import numpy as np
import torch
from PIL import Image

REPO = str(pathlib.Path(__file__).resolve().parents[1])
if REPO not in sys.path:
    sys.path.insert(0, REPO)
# The current (conv Wyner-Ziv) codec lives in the Stage-2 experiment package.
_S2 = os.path.join(REPO, "experiments", "stage2_twophase")
if _S2 not in sys.path:
    sys.path.insert(0, _S2)

from config import CONFIG                      # noqa: E402
from models import SemComSystem, FadingChannel # noqa: E402


# ---------------------------------------------------------------------------
#  SemCom pipeline (stateful, one episode at a time)
# ---------------------------------------------------------------------------

class SemComPipeline:
    """
    Wraps VAE + Ctrl-World + SemComSystem and holds the per-episode history.

    step(obs_rgb, prev_action) -> (x_tilde_uint8, timings)

    `prev_action` is the action this server returned on the previous request —
    the one the robot has just executed to arrive at `obs_rgb`.  In the notation
    of CLAUDE.md that is a_t, the action conditioning for predicting z_hat_t, so
    there is no circular dependency on the action we are about to produce.
    """

    def __init__(self, config, vae, ctrl_world, system, device, mode,
                 codec=None, wz_channel=None, wz_params=None, sscc_cfg=None, dvst=None):
        self.cfg        = config
        self.vae        = vae
        self.ctrl_world = ctrl_world
        self.system     = system          # legacy SemComSystem (None when conv codec is used)
        self.device     = device
        self.mode       = mode

        # -- current conv Wyner-Ziv codec (ConvWZCodec) + receiver composite ---- #
        # When `codec` is set, the `full`/`nochannel` path uses it instead of the
        # legacy refinement diffusion.  Routing params come from the checkpoint cfg
        # (thr, recv_thr) and the CLI (route_thr, k_calm, k_dist).
        self.sscc_cfg   = sscc_cfg     # traditional streaming SSCC baseline (H.264/H.265 + LDPC + QAM)
        self.sscc_link  = None
        self.sscc_stats = {"frames": 0, "symbols": 0, "lost": 0, "outage": 0, "tx": 0, "req": 0, "req_lost": 0}
        if sscc_cfg is not None:
            from baselines.traditional.nr_link import NRLink
            tb = int(round(sscc_cfg["kbps"] * 1000 / sscc_cfg["fps"] / 8))
            self.sscc_link = NRLink(sscc_cfg["channel"], sscc_cfg["snr_db"], tb_bytes=tb,
                                    re_budget=sscc_cfg["re_budget"], max_tx=sscc_cfg["max_tx"],
                                    bler_target=sscc_cfg["bler"], cdl_model=sscc_cfg["cdl_model"],
                                    fixed_mcs=sscc_cfg["mcs"])
            print(f"[SemCom] SSCC NR link: {sscc_cfg['channel']} @ {sscc_cfg['snr_db']} dB -> MCS {self.sscc_link.mcs[0]} "
                  f"(Qm={self.sscc_link.mcs[1]}, R={self.sscc_link.mcs[2]:.2f}); TB {tb} B, budget "
                  f"{self.sscc_link.re_budget} RE/frame, HARQ<= {sscc_cfg['max_tx']} tx"
                  f"{' (fixed MCS: same REs at every SNR)' if sscc_cfg['mcs'] is not None else ''}", flush=True)
        self.codec      = codec
        self.dvst       = dvst        # baselines.dvst.model.DVST (mode dvst)
        self.dvst_gop   = 0           # >0: every dvst_gop-th request of an episode is intra-coded (GOP); 1 = all intra
        self.wz_channel = wz_channel
        self.wz_thr = self.wz_recv_thr = self.route_thr = self.k_calm = self.k_dist = None
        self.k_fixed = 2
        if wz_params is not None:
            self.wz_thr      = wz_params["thr"]
            self.wz_recv_thr = wz_params["recv_thr"]
            self.route_thr   = wz_params["route_thr"]
            self.k_calm      = wz_params["k_calm"]
            self.k_dist      = wz_params["k_dist"]
            self.k_fixed     = wz_params.get("k_fixed", 2)
        # learned transmitter-side change mask (MaskNet on z_t only) when the codec was trained with --mask_mode net
        self.mask_net = self.mask_tau = None
        # --mask_mode none + residual codec: encode the full z_t, z~ = z_hat + dec([s~, z_hat]) (no mask, no gate)
        self.wz_nomask = wz_params is not None and wz_params.get("mask_mode") == "none"
        if wz_params is not None and wz_params.get("mask_mode") == "net":
            from conv_codec import MaskNet
            _mk = torch.load(wz_params["mask_ckpt"], map_location=device)
            self.mask_net = MaskNet().to(device).eval(); self.mask_net.load_state_dict(_mk["net"]); self.mask_tau = _mk["tau"]
            print(f"[SemCom] learned change mask {wz_params['mask_ckpt']} tau={self.mask_tau:.4f} (replaces |z_t - z_prev|^2 > thr)", flush=True)

        self.num_history = config["num_history"]
        self.num_pred    = config["num_pred"]
        self.action_dim  = config["action_dim"]
        self.n_ddim      = config.get("ctrl_world_n_steps", 10)
        self.t_second    = config.get("noise_level_second", 0)

        # Strided history + keyframe re-anchoring, matching experiments/rollout_collect.py.
        # Consecutive history was measured at 0.2759 latent error (copy-last-frame is
        # 0.287, i.e. no better than doing nothing); stride 8 drops it to 0.1639 with
        # no retraining, and N=16 anchors take it to 0.0838.
        self.stride   = int(config.get("history_stride", 1))
        self.reanchor = int(config.get("reanchor", 0))
        # Feed the TRUE latent into the history instead of the reconstruction.
        # Not deployable — the receiver never holds z_t for a non-anchor frame —
        # but it removes closed-loop drift entirely, so whatever damage survives
        # belongs to the channel and the refinement rather than to accumulation.
        self.clean_history = bool(config.get("clean_history", False))
        # Frames the strided window reaches back over.
        self.span = (self.num_history - 1) * self.stride + 1

        self.pose_meta = None     # set (dict: mean, std, scale) when the Stage-1 checkpoint is the pose-only predictor
        self.episode = None
        self.reset()

    def reset(self):
        """Clear per-episode state.  Called on every episode boundary."""
        # Buffers must span the whole strided window, not just num_history frames.
        self.z_hist = deque(maxlen=self.span)
        # One longer than the latent buffer: the newest action a_t belongs to the
        # future slots, so a full strided history still needs `span` entries behind it.
        self.a_hist = deque(maxlen=self.span + 1)
        # Actions are zero-padded until the robot has actually moved.
        for _ in range(self.span + 1):
            self.a_hist.append(np.zeros(self.action_dim, dtype=np.float32))
        self.frame_idx = 0        # index within the episode
        self.chunk     = None     # cached (1, num_pred, C, H, W) prediction
        self.chunk_pos = 0        # which frame of the cached chunk comes next
        self.last_zhat = None     # last Ctrl-World prediction latent (for the 3-panel dump)
        self._sscc_reset()
        self.z_prev_true = None   # previous TRUE latent z_{t-1} (transmitter, WZ-clean) for the change mask
        # wz2cam (chunk-30, two-camera) state
        self.w_n = 0              # requests handled this episode (0 = next one is the anchor)
        self.w_H = None           # (6,4,28,56) output slots of the previous chunk = history of the next prediction
        self.w_astream = []       # every executed action, one per control step (the policy's returned chunks)
        self.last_actions = np.zeros((0, 7), dtype=np.float32)
        self.w_pstream = []       # pose-conditioned predictor: robot pose (ee xyz + 9 joints) at every control step index, index 0 = anchor frame
        self.w_pose_in = None     # the 'pose' rows of the request being handled (set by the main loop)
        self.w_between_store = {}  # step -> {cam: frame}, streamed by the client during chunk 0
        self.w_between = None     # in-between frames of the chunk just executed (request 1 only), see main loop
        self.w_zprev = None       # previous request's TRUE latent (transmitter side)
        # dvst state: (latent, decoded semantic map) of the previous frame, one pair per side
        self.d_tx = None          # transmitter's noise-free simulation of the receiver
        self.d_rx = None          # receiver's actual (channel-corrupted) reconstruction
        self.d_stats = {}
        self.d_n = 0              # requests handled this episode (GOP counter)

    def _sscc_reset(self):
        """New episode -> fresh streaming encoder/decoder (first frame is a keyframe)."""
        c = getattr(self, "sscc_cfg", None)
        if c is None:
            return
        self.sscc_streams = {}          # camera id -> (StreamEncoder, StreamDecoder); created on first use

    def _sscc_frame(self, cam, img):
        """One camera's frame through its own video stream + the NR link.  Returns (decoded | None, info)."""
        from baselines.traditional.stream_codec import StreamEncoder, StreamDecoder
        c = self.sscc_cfg
        if cam not in self.sscc_streams:
            self.sscc_streams[cam] = (StreamEncoder(c["codec"], gop=c["gop"], fps=c["fps"], kbps=c["kbps"], chroma=c["chroma"]),
                                      StreamDecoder(c["codec"], conceal="drift"))
        enc, dec = self.sscc_streams[cam]
        rx, info = self.sscc_link.transmit(enc.encode(img))
        st = self.sscc_stats
        st["frames"] += 1; st["symbols"] += info["n_symbols"]; st["tx"] += info["n_tx"]
        st["lost"] += int(not info["ok"]); st["outage"] += int(info["outage"])
        if not info["ok"] and c.get("kf_on_loss", True):
            enc.request_keyframe()           # receiver asks for a keyframe on THIS stream after the loss
            st["kf_req"] = st.get("kf_req", 0) + 1
        return dec.decode(rx), info        # decode(None) keeps the decoder state consistent when the frame was lost

    # -- helpers ---------------------------------------------------------- #

    def _to_tensor(self, obs_rgb: np.ndarray) -> torch.Tensor:
        """(H,W,3) uint8 -> (1,3,H,W) float32 in [0,1], which VAEWrapper expects."""
        x = torch.from_numpy(obs_rgb).float().div_(255.0)
        return x.permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _to_uint8(self, x: torch.Tensor) -> np.ndarray:
        """(1,3,H,W) float [0,1] -> (H,W,3) uint8."""
        x = x[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        return (x * 255.0).round().astype(np.uint8)

    def _history_tensor(self) -> torch.Tensor:
        """
        (1, num_history, C, H, W).  Before the buffer fills, the oldest frame is
        repeated — at episode start the arm is at its home pose and the scene is
        static, so repeat-padding is a mild approximation.  It only affects the
        first `num_history` steps of a ~300-step episode.
        """
        frames = list(self.z_hist)          # each (C, H, W), oldest first
        idx = self._hidx(len(frames))
        out = torch.stack([frames[j] for j in idx], dim=0).unsqueeze(0)
        assert out.ndim == 5 and out.shape[1] == self.num_history, \
            f"history tensor must be (1, {self.num_history}, C, H, W), got {tuple(out.shape)}"
        return out

    def _hidx(self, n):
        """Strided history indices into a buffer of length n, oldest first.

        Identical to rollout_collect.py / the offline rollouts: slots sit at
        n-1, n-1-stride, n-1-2*stride, ...  Clamped at 0, so early in an episode
        the oldest slots repeat the first frame rather than reaching off the end.
        """
        return [max(0, n - 1 - i * self.stride) for i in range(self.num_history)][::-1]

    def _action_tensor(self) -> torch.Tensor:
        """(1, num_history + num_pred, action_dim), oldest first.

        History slots use the SAME strided indices as the latents.  The num_pred
        future slots are the actions the world model is being asked to predict
        under — offline those come from the recorded demo, but online the policy
        has not produced them yet, so they repeat the most recent action.  With
        num_pred=1 there is no approximation: the single future slot is a_t, the
        action the robot just executed.  For num_pred>1 this is an approximation
        that only a chunking policy could remove.
        """
        a = np.stack(list(self.a_hist), axis=0)
        # a[-1] is a_t, the action that produced the frame being predicted, so the
        # history slots must come from a[:-1] (ending at a_{t-1}) and the future
        # slots start at a_t.  Offline this is cat([act[hidx], act[t:t+K]]), where
        # hidx tops out at t-1 — matching that split exactly matters, because an
        # off-by-one here shifts every history slot by one control step.
        past = a[:-1]
        idx = self._hidx(len(past))
        hist = past[idx]                                     # (num_history, action_dim)
        fut = np.repeat(a[-1][None, :], self.num_pred, axis=0)
        out = np.concatenate([hist, fut], axis=0)
        return torch.from_numpy(out).unsqueeze(0).to(self.device)

    # -- current conv Wyner-Ziv reconstruction --------------------------- #

    @torch.no_grad()
    def _wz_reconstruct(self, z_t, z_hat, z_prev):
        """Conv WZ codec + receiver disagreement composite (ConvWZCodec).

        Transmitter (WZ-blind to z_hat): change mask m from z_t vs the true z_{t-1},
        encode z_t*m, route k channels by the change-cell count, send the first k
        through the channel.  Receiver: fill the dropped channels with the prior mean
        mu_p(z_hat) (WZ-legal), decode, then composite z~ = g*rec + (1-g)*z_hat with
        g = m * 1[||rec - z_hat||^2 > recv_thr].  Mirrors decode_arms_alloc.py.
        """
        # change mask (WZ-clean).  No true previous latent yet -> send everything.
        if z_prev is None:
            m = torch.ones_like(z_t[:, :1])
        else:
            m = (((z_t - z_prev) ** 2).mean(1, keepdim=True) > self.wz_thr).float()

        if self.mode == "nochannel":
            k = 0                                               # transmit nothing -> all from prior
        else:
            k = self.k_dist if m.sum().item() > self.route_thr else self.k_calm

        mu_e, _ = self.codec.encode(z_t * m)                    # (1, Dch, H, W)
        mu_p, _ = self.codec.prior(z_hat)                       # prior mean from the prediction
        B, Dc, Hh, Ww = mu_e.shape
        s_t  = self.wz_channel(mu_e.flatten(1)).view(B, Dc, Hh, Ww)
        keep = (torch.arange(Dc, device=self.device) < k).float()[None, :, None, None]
        s_mix = keep * s_t + (1.0 - keep) * mu_p               # dropped channels <- prior mean
        rec  = self.codec.decode(s_mix)
        g = m * (((rec - z_hat) ** 2).mean(1, keepdim=True) > self.wz_recv_thr).float()
        return g * rec + (1.0 - g) * z_hat

    # -- two-camera chunk-30 pipeline (PI0Fast) --------------------------- #

    WZ_CHUNK, WZ_PS, WZ_K = 30, 5, 6      # chunk length, spacing of the generated slots, slots per chunk

    @torch.no_grad()
    def _step_wz2cam(self, obs, prev_action):
        """One request = one 30-step chunk boundary.  `obs` = {camera id: image}; returns {camera id: image}.

        Mirrors experiments/decode_arms_wz_chunk30_2cam.py, but closed loop: the history is the previous
        chunk's output slots (5 predicted frames + the reconstructed boundary frame), not true latents.
        """
        t = {}
        if not isinstance(obs, dict) or len(obs) != 2:
            raise ValueError("mode wz2cam needs two cameras (images_b64 with 2 entries)")
        ids = sorted(obs, key=lambda k: int(k))
        C, PS, K = self.WZ_CHUNK, self.WZ_PS, self.WZ_K

        # actions the policy returned for the chunk just executed (one per control step)
        if prev_action is not None:
            pa = np.array(prev_action, dtype=np.float32)            # copy
            pa = pa if pa.ndim == 2 else pa[None]
            pa[:, 3:6] = 0.0                                          # client zeroes the rotation dims (vla_runner.py:275)
            pa[:, 6] = np.where(pa[:, 6] > 0, 1.0, -1.0)              # client treats the gripper as a sign test; demos are +-1
            self.last_actions = pa.copy()
            self.w_astream.extend(pa)

        if self.pose_meta is not None:
            rows = self.w_pose_in
            if rows is None or rows.ndim != 2 or rows.shape[1] != 12:
                raise RuntimeError("pose-conditioned predictor: the request needs 'pose' = rows of 12 floats [ee_xyz, 9 joints] "
                                   f"(got {None if rows is None else rows.shape})")
            if self.w_n == 0:
                self.w_pstream = [rows[-1]]                                     # anchor: pose at step index 0
            else:
                if len(rows) < C:
                    raise RuntimeError(f"pose rows for a chunk request must cover the {C} executed steps, got {len(rows)}")
                self.w_pstream.extend(rows[-C:])                                # indices C*(n-1)+1 .. C*n; the last row belongs to this image
            z = (rows - self.pose_meta["mean"]) / self.pose_meta["std"]
            if np.abs(z).max() > 6.0:
                print(f"[SemCom] WARNING: pose outside 6 sigma of the training range (max |z|={np.abs(z).max():.1f}); units / frame / joint order?", flush=True)
        t0 = time.perf_counter()
        zt = torch.cat([self.vae.encode(self._to_tensor(obs[k])) for k in ids], dim=-1)    # (1,4,28,56)
        t["vae_enc"] = time.perf_counter() - t0
        n = self.w_n

        def render(z):
            return {ids[0]: self._to_uint8(self.vae.decode(z[..., :28])),
                    ids[1]: self._to_uint8(self.vae.decode(z[..., 28:]))}

        if n == 0:                                   # anchor: sent uncoded, seeds the history
            self.w_H = zt[0].unsqueeze(0).repeat(K, 1, 1, 1)
            self.w_zprev = zt; self.w_n = 1; self.last_zhat = None
            self.wz_dbg = {"zt": zt[0].half().cpu().numpy()}
            t["anchor"] = True
            return render(zt), t

        if n == 1 and getattr(self, "w_between", None):
            # request 1 with the in-between frames of chunk 0: history = TRUE frames at steps 5,10,..,25,30 (stride 5, ending at
            # the boundary frame).  This request is uncoded (like the anchor); the first prediction is request 2, from clean history.
            bt = self.w_between
            if len(bt) == 2 and all(len(bt[k]) == PS for k in ids):
                zb = [torch.cat([self.vae.encode(self._to_tensor(bt[k][i])) for k in ids], dim=-1) for i in range(PS)]
                self.w_H = torch.cat(zb + [zt], dim=0)                 # (6,4,28,56): steps 5,10,15,20,25,30
                self.w_zprev = zt; self.w_n = 2; self.last_zhat = None
                self.wz_dbg = {"zt": zt[0].half().cpu().numpy()}
                t["warm_start"] = True
                return render(zt), t
            print(f"[SemCom] WARNING: between_b64 needs 5 frames per camera ({ {k: len(v) for k, v in bt.items()} }); falling back to the repeated-anchor history", flush=True)

        if getattr(self, "oracle_history", False) and n >= 2:
            # history = true frames at steps 30(n-2)+5..+25 (streamed in-between frames) + the true boundary frame of request n-1
            steps = [C * (n - 2) + PS * i for i in range(1, K)]
            st = self.w_between_store
            if all(q in st for q in steps):
                zb = [torch.cat([self.vae.encode(self._to_tensor(st[q][k])) for k in ids], dim=-1) for q in steps]
                self.w_H = torch.cat(zb + [self.w_zprev], dim=0)
                t["oracle_hist"] = True
            else:
                print(f"[SemCom] WARNING: oracle history missing steps {[q for q in steps if q not in st]} at request {n}; using the loop history", flush=True)

        # -- side information: predict this boundary frame from the previous chunk --------- #
        t0 = time.perf_counter()
        A = self.w_astream
        base = C * (n - 1)                           # frame index of the last history slot (= t-1)
        if self.pose_meta is None and len(A) < base + 1:
            raise RuntimeError(f"action stream too short ({len(A)} < {base + 1}); did the robot execute the whole chunk?")
        if self.pose_meta is not None:
            # same indexing as experiments/precompute_pose_rollout.py: history = frames base-5i (i=0..5, oldest first), future slots = base+5j (j=1..6, last = this frame)
            P = np.stack(self.w_pstream)
            if len(P) < base + C + 1:
                raise RuntimeError(f"pose stream too short ({len(P)} < {base + C + 1})")
            idx = [max(0, base - PS * i) for i in range(self.num_history)][::-1] + [base + PS * j for j in range(1, K + 1)]
            pe = np.concatenate([(P[idx] - self.pose_meta["mean"]) / self.pose_meta["std"] * self.pose_meta["scale"], np.ones((len(idx), 1), np.float32)], 1)
            ac = torch.from_numpy(pe.astype(np.float32)).unsqueeze(0).to(self.device)
            F = self.ctrl_world.predict_next_latent(self.w_H.unsqueeze(0), ac, n_steps=self.n_ddim, init_scale=True).float()[0]
        else:
            a_hist = np.stack([A[max(0, base - PS * i)] for i in range(self.num_history)][::-1])
            tt = base + 1
            fut = np.stack([np.mean(A[tt + PS * (j - 1): min(tt + PS * j, len(A))], axis=0) for j in range(1, K + 1)])
            ac = torch.from_numpy(np.concatenate([a_hist, fut], 0)).unsqueeze(0).to(self.device)
            F = self.ctrl_world.predict_next_latent(self.w_H.unsqueeze(0), ac, n_steps=self.n_ddim).float()[0]   # (K,4,28,56)
        zh = F[-1:].clone()                                                                                   # prediction of this frame
        self.last_zhat = zh[..., :28]
        t["ctrl_world"] = time.perf_counter() - t0

        # -- transmitter (WZ-blind) + channel + receiver ----------------------------------- #
        t0 = time.perf_counter()
        if self.wz_nomask:
            m = torch.ones_like(zt[:, :1])
        elif self.mask_net is not None:
            m = (torch.sigmoid(self.mask_net(zt)) > self.mask_tau).float()
        else:
            m = (((zt - self.w_zprev) ** 2).mean(1, keepdim=True) > self.wz_thr).float()
        k = 0 if self.k_fixed < 0 else self.k_fixed
        mu_e, _ = self.codec.encode(zt * m)
        mu_p, _ = self.codec.prior(zh)
        if k > 0:
            s_t = self.wz_channel(mu_e[:, :k].flatten(1)).view(1, k, *mu_e.shape[2:])   # only the k sent channels use the channel
            s_mix = torch.cat([s_t, mu_p[:, k:]], dim=1)
        else:
            s_mix = mu_p
        rec = self.codec.decode(s_mix, zh if self.codec.residual else None, None, self.wz_channel.snr_db)
        if self.wz_nomask:
            g = torch.ones_like(m)
        else:
            g = m * (((rec - zh) ** 2).mean(1, keepdim=True) > self.wz_recv_thr).float()
        z_tilde = g * rec + (1.0 - g) * zh
        t["wz"] = time.perf_counter() - t0
        self.wz_stats = {"k": k, "mask_cells": int(m.sum().item()), "gate_cells": int(g.sum().item())}
        if getattr(self.wz_channel, "last", None):
            self.wz_stats.update(self.wz_channel.last)
        self.wz_dbg = {"zt": zt[0].half().cpu().numpy(), "zh": zh[0].half().cpu().numpy(),
                       "ztilde": z_tilde[0].half().cpu().numpy(), "rec": rec[0].half().cpu().numpy(), "mask": m[0, 0].cpu().numpy().astype(np.uint8),
                       "gate": g[0, 0].cpu().numpy().astype(np.uint8)}

        # history of the next prediction = this chunk's output slots, last one replaced by the reconstruction
        F[-1] = z_tilde[0]
        self.w_H = F
        self.w_zprev = zt
        self.w_n += 1
        t0 = time.perf_counter()
        out = render(z_tilde)
        t["vae_dec"] = time.perf_counter() - t0
        return out, t

    # -- DVST baseline (two cameras) --------------------------------------- #

    @torch.no_grad()
    def _step_dvst(self, obs, prev_action):
        """One request = one frame pair.  Mirrors Fig. 2 of the DVST paper: the transmitter encodes z_t given
        ITS reference (noise-free simulated receiver output, Eq. 2); the receiver decodes given ITS reference
        (what it actually reconstructed).  The first frame of an episode is intra-coded (no contexts)."""
        t = {}
        if not isinstance(obs, dict) or len(obs) != 2:
            raise ValueError("mode dvst needs two cameras (images_b64 with 2 entries)")
        ids = sorted(obs, key=lambda k: int(k))
        net = self.dvst
        t0 = time.perf_counter()
        zt = torch.cat([self.vae.encode(self._to_tensor(obs[k])) for k in ids], dim=-1)    # (1,4,28,56)
        t["vae_enc"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        snr = self.wz_channel.snr_db
        if self.dvst_gop > 0 and self.d_n % self.dvst_gop == 0:
            self.d_tx = self.d_rx = None                 # new GOP: intra frame (no reference), resets drift
        self.d_n += 1
        c_tx, d_tx = net.contexts(*self.d_tx) if self.d_tx is not None else (None, None)
        c_rx, d_rx = net.contexts(*self.d_rx) if self.d_rx is not None else (None, None)
        e = net.encode(zt, c_tx, d_tx, snr)
        s_tx = e["s"] * e["keep"]
        y_sim, z_sim = net.decode(s_tx, e["idx"], c_tx, d_tx)                 # transmitter's noise-free simulation
        s_hat = self.wz_channel(s_tx, e["keep"])                              # the link
        y_hat, z_hat = net.decode(s_hat, e["idx"], c_rx, d_rx)                # what the receiver reconstructs
        self.d_tx = (z_sim, y_sim)
        self.d_rx = (z_hat, y_hat)
        t["dvst"] = time.perf_counter() - t0

        H, W = zt.shape[2:]
        sent = float(e["k_q"].sum().item())
        self.d_stats = {"sent_reals": sent, "frac16": sent / (16 * H * W), "k_mean": sent / (H * W),
                        "mse": float(((z_hat - zt) ** 2).mean().item()), "intra": c_tx is None}
        self.wz_stats = dict(self.d_stats)
        self.wz_dbg = {"zt": zt[0].half().cpu().numpy(), "ztilde": z_hat[0].half().cpu().numpy(),
                       "k": e["k_q"][0, 0].cpu().numpy().astype(np.uint8)}
        t0 = time.perf_counter()
        out = {ids[0]: self._to_uint8(self.vae.decode(z_hat[..., :28])),
               ids[1]: self._to_uint8(self.vae.decode(z_hat[..., 28:]))}
        t["vae_dec"] = time.perf_counter() - t0
        return out, t

    # -- main entry ------------------------------------------------------- #

    @torch.no_grad()
    def step(self, obs_rgb: np.ndarray, prev_action):
        t = {}
        if self.mode == "bypass":
            return obs_rgb, t

        if self.mode == "wz2cam":
            return self._step_wz2cam(obs_rgb, prev_action)

        if self.mode == "dvst":
            return self._step_dvst(obs_rgb, prev_action)

        if self.mode == "sscc":
            # obs_rgb is one image, or a dict {camera id: image} for a multi-camera policy (e.g. PI0Fast uses 2).
            # Every camera is its own video stream over the same link; the edge can act only if ALL arrive.
            t0 = time.perf_counter()
            multi = isinstance(obs_rgb, dict)
            imgs = obs_rgb if multi else {0: obs_rgb}
            outs, lost = {}, False
            for cam, img in imgs.items():
                y, info = self._sscc_frame(cam, img)
                outs[cam] = y
                lost = lost or (not info["ok"])
            self.sscc_stats["req"] += 1; self.sscc_stats["req_lost"] += int(lost)
            t["sscc"] = time.perf_counter() - t0
            if lost:                             # a camera frame is missing: the edge has NO complete input, so no action
                return None, t
            return (outs if multi else outs[0]), t

        self.a_hist.append(
            np.asarray(prev_action, dtype=np.float32)
            if prev_action is not None
            else np.zeros(self.action_dim, dtype=np.float32)
        )

        t0 = time.perf_counter()
        x     = self._to_tensor(obs_rgb)
        z_t   = self.vae.encode(x)                       # (1, C, H, W)
        t["vae_enc"] = time.perf_counter() - t0

        # Previous TRUE latent for the WZ-clean change mask (the transmitter holds its
        # own past observations).  Captured before overwriting, so this frame sees
        # z_{t-1} and the next frame will see this z_t.  Updated in EVERY mode so it is
        # always current, even across anchor / vae / predict early returns.
        z_prev = self.z_prev_true
        self.z_prev_true = z_t

        if self.mode == "vae_channel":
            # Baseline: send the RAW VAE latent (4*28*28 reals, no prediction / no WZ) over the channel.
            t0 = time.perf_counter()
            B, C, H, W = z_t.shape
            z_rx = self.wz_channel(z_t.flatten(1)).view(B, C, H, W)
            x_tilde = self.vae.decode(z_rx)
            t["vae_dec"] = time.perf_counter() - t0
            self.z_hist.append(z_t[0])
            return self._to_uint8(x_tilde), t

        if self.mode == "vae":
            t0 = time.perf_counter()
            x_tilde = self.vae.decode(z_t)
            t["vae_dec"] = time.perf_counter() - t0
            self.z_hist.append(z_t[0])
            return self._to_uint8(x_tilde), t

        # -- keyframe / warm-up anchoring ---------------------------------- #
        # The offline rollouts seed the loop with `span` ground-truth latents and
        # then re-anchor every `reanchor` frames.  An anchor is a frame the robot
        # sends uncoded, so the receiver holds the true latent; error at an anchor
        # is 0.0000 and the loop cannot accumulate past it.
        is_anchor = (
            self.frame_idx < self.span                                  # warm-up seed
            or (self.reanchor > 0 and self.frame_idx % self.reanchor == 0)
        )
        if is_anchor:
            x_tilde = self.vae.decode(z_t)
            self.z_hist.append(z_t[0])
            self.frame_idx += 1
            self.chunk = None                     # history jumped; drop stale chunk
            self.last_zhat = None                 # anchor: no prediction this frame
            t["anchor"] = True
            return self._to_uint8(x_tilde), t

        # -- Wyner-Ziv side information (receiver-only, no access to s~_t) -- #
        t0 = time.perf_counter()
        if len(self.z_hist) == 0:
            # First frame of an episode: nothing to condition on.  Fall back to
            # the observed latent so the refinement still has a sane prior.
            z_hat = z_t
        else:
            # One Ctrl-World call per num_pred frames, matching the offline loop.
            if self.chunk is None or self.chunk_pos >= self.num_pred:
                self.chunk = self.ctrl_world.predict_next_latent(
                    self._history_tensor(), self._action_tensor(), n_steps=self.n_ddim,
                )                                        # (1, num_pred, C, H, W)
                self.chunk_pos = 0
            # Ctrl-World runs in fp16; the refinement network is fp32.
            z_hat = self.chunk[:, self.chunk_pos].float()
            self.chunk_pos += 1
        self.last_zhat = z_hat        # stash the prediction (latent only, no decode cost)
        t["ctrl_world"] = time.perf_counter() - t0

        # -- raw prediction, no Stage 2 at all ----------------------------- #
        # `nochannel` is NOT this: it zeroes s~ but still runs the refinement, and
        # the refinement is residual (`z_hat + delta`), so it emits z_hat + delta(0).
        # Nothing else in this file renders z_hat itself, which is what separates a
        # Stage-1 failure from a Stage-2 one.  Pair with --clean_history to drop
        # drift as well and see the predictor's ceiling.
        if self.mode == "predict":
            x_tilde = self.vae.decode(z_hat)
            self.z_hist.append(z_t[0] if self.clean_history else z_hat[0])
            self.frame_idx += 1
            t["vae_dec"] = time.perf_counter() - t0
            return self._to_uint8(x_tilde), t

        # -- transmitter + receiver -------------------------------------- #
        t0 = time.perf_counter()
        if self.codec is not None:
            # CURRENT conv Wyner-Ziv path (mirrors decode_arms_alloc.py conv_wz).
            z_tilde = self._wz_reconstruct(z_t, z_hat, z_prev)
            t["wz"] = time.perf_counter() - t0
        else:
            # LEGACY refinement-diffusion path (SemComSystem checkpoint).
            _, _, s_t = self.system.jscc_encoder(z_t, sample=False)
            s_tilde   = self.system.channel(s_t)
            if self.mode == "nochannel":
                s_tilde = torch.zeros_like(s_tilde)
            t["jscc"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            z_tilde = self.system.refinement_diffusion.sdedit_refine(
                z_hat, s_tilde, noise_level=self.t_second, n_steps=self.n_ddim,
            )
            t["refine"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        x_tilde = self.vae.decode(z_tilde)
        t["vae_dec"] = time.perf_counter() - t0

        # History is the RECONSTRUCTED latent — what the receiver would actually
        # have at the next step, not the ground-truth z_t.
        # The policy always sees the reconstruction; only what goes BACK into the
        # history changes, so --clean_history isolates the refinement from drift.
        self.z_hist.append(z_t[0] if self.clean_history else z_tilde[0])
        self.frame_idx += 1
        return self._to_uint8(x_tilde), t


# ---------------------------------------------------------------------------
#  Model construction
# ---------------------------------------------------------------------------

def build_pipeline(args, config, device):
    if args.mode == "bypass":
        print("[SemCom] mode=bypass — no SemCom models loaded (policy only).")
        return SemComPipeline(config, None, None, None, device, "bypass")

    if args.mode == "sscc":
        cfg = dict(codec=args.sscc_codec, gop=args.sscc_gop, fps=args.sscc_fps, kbps=args.sscc_kbps, chroma=args.sscc_chroma,
                   channel=config.get("channel_type", "awgn"), snr_db=config["snr_db"],
                   re_budget=(args.sscc_re_budget or None) if args.sscc_mcs >= 0 else args.sscc_re_budget,
                   max_tx=args.sscc_max_tx, bler=args.sscc_bler, kf_on_loss=bool(args.sscc_kf_on_loss), mcs=(args.sscc_mcs if args.sscc_mcs >= 0 else None),
                   cdl_model=args.cdl_model)
        print(f"[SemCom] mode=sscc: {cfg['codec']} CBR {cfg['kbps']} kbps @ {cfg['fps']} fps, GOP {cfg['gop']}, NR link")
        return SemComPipeline(config, None, None, None, device, "sscc", sscc_cfg=cfg)

    from vae_wrapper import VAEWrapper
    print(f"[SemCom] VAE: {config.get('vae_model_name')}")
    vae = VAEWrapper(config.get("vae_model_name", "stabilityai/sd-vae-ft-mse")).to(device)

    ctrl_world = None
    system     = None
    codec      = None
    wz_channel = None
    wz_params  = None
    cdl_kw = {"model": args.cdl_model, "delay_spread": args.cdl_delay_spread,
              "carrier_frequency": args.cdl_carrier_freq, "max_speed": args.cdl_max_speed}
    if args.mode == "vae_channel":
        wz_channel = FadingChannel(config["snr_db"], channel_type=config.get("channel_type", "awgn"),
                                   cdl_kwargs=cdl_kw)
        print(f"[SemCom] vae_channel: raw VAE latent over {config.get('channel_type','awgn')} "
              f"@ {config['snr_db']} dB" + (f" (CDL-{args.cdl_model})" if config.get('channel_type') == 'cdl' else ""))

    dvst = None
    if args.mode == "dvst":
        if not args.dvst_ckpt:
            raise SystemExit("--mode dvst needs --dvst_ckpt")
        sys.path.insert(0, os.path.join(REPO, "baselines", "dvst"))
        from model import DVST, MaskedChannel               # baselines/dvst/model.py
        dk = torch.load(args.dvst_ckpt, map_location="cpu"); dc = dk["cfg"]
        dvst = DVST(dc["C_vae"], dc["cy"], dc["cs"], dc["w"], dc["nb"], eta_prime=dc["eta_prime"]).to(device)
        dvst.load_state_dict(dk["net"]); dvst.eval(); dvst.alloc_snr = args.dvst_alloc_snr; dvst.eta_prime *= args.dvst_eta_scale
        wz_channel = MaskedChannel(config["snr_db"], config.get("channel_type", "awgn"), cdl_kw).to(device)
        print(f"[SemCom] DVST baseline from {args.dvst_ckpt}: lam={dc['lam']} trained on {dc['channel']} "
              f"snr={dc.get('snr_range') if dc.get('snr_range', [None])[0] is not None else dc['snr']}; "
              f"serving over {config.get('channel_type', 'awgn')} @ {config['snr_db']} dB", flush=True)

    if args.mode in ("predict", "nochannel", "full", "wz2cam"):
        from ctrl_world_wrapper import CtrlWorldWrapper
        svd_path = args.svd_path or config.get("svd_model_name")
        print(f"[SemCom] Ctrl-World: SVD={svd_path}  num_pred={config['num_pred']}")
        ck = torch.load(args.stage1_ckpt, map_location="cpu")
        s1meta = ck.get("meta", {}) or {}
        pose_meta = None
        if s1meta.get("pose_only"):       # pose-conditioned predictor (stage1_rollout_finetune --pose): conditioning = robot pose, not actions
            pose_meta = {"mean": np.asarray(s1meta["pose_mean"], np.float32), "std": np.asarray(s1meta["pose_std"], np.float32),
                         "scale": float(s1meta.get("pose_scale", 1.0))}
            print(f"[SemCom] POSE-conditioned predictor (pose_dim={s1meta['pose_dim']}, unfreeze={s1meta.get('unfreeze')}): the client must send 'pose' rows", flush=True)
        ctrl_world = CtrlWorldWrapper(
            action_dim          = s1meta["pose_dim"] if pose_meta else config["action_dim"],
            num_history         = config["num_history"],
            num_pred            = config["num_pred"],
            svd_path            = svd_path,
            ctrl_ckpt           = None,
            freeze_unet         = True,
            finetune_cross_attn = True if pose_meta else config.get("finetune_unet_cross_attn", False),
            extra_unfreeze      = tuple(s1meta.get("unfreeze", [])) if pose_meta else (),
            dtype               = torch.float16,
        ).to(device)

        # Stage-1 weights.  BOTH parts matter: loading only action_encoder_state
        # silently discards ~100M trained cross-attention parameters.
        if "action_encoder_state" in ck:
            ctrl_world.action_encoder.load_state_dict(
                ck["action_encoder_state"], strict=False)
            print(f"[SemCom] Stage-1 action_encoder restored "
                  f"({len(ck['action_encoder_state'])} tensors)")
        else:
            print("[SemCom] WARNING: no action_encoder_state in Stage-1 checkpoint.")
        if "unet_cross_attn_state" in ck:
            ctrl_world.load_unet_cross_attn_state_dict(ck["unet_cross_attn_state"])
            print(f"[SemCom] Stage-1 unet_cross_attn restored "
                  f"({len(ck['unet_cross_attn_state'])} tensors)")
        else:
            print("[SemCom] WARNING: no unet_cross_attn_state — the UNet is stock SVD.")
        if pose_meta is not None:
            ctrl_world.load_unet_extra_state_dict(ck["unet_extra_state"])
            print(f"[SemCom] Stage-1 unet_extra restored ({len(ck['unet_extra_state'])} tensors)", flush=True)
        ctrl_world.eval()

        # `predict` renders z_hat and never touches Stage 2, so it must not require
        # a Stage-2 checkpoint — the whole point is to score Stage 1 on its own.
        if args.mode != "predict":
            sk   = torch.load(args.stage2_ckpt, map_location="cpu")
            cfg2 = sk.get("cfg", {})
            arch = cfg2.get("arch", "legacy")
            if arch == "conv_wz":
                # CURRENT model: conv Wyner-Ziv codec (no refinement diffusion).
                from conv_codec import ConvWZCodec
                codec = ConvWZCodec(4, cfg2["conv_w"], cfg2["conv_dch"], cfg2["conv_nb"], residual=bool(cfg2.get("residual", False)), snr_cond=bool(cfg2.get("snr_cond", False))).to(device)
                codec.load_state_dict(sk["net"])
                codec.eval()
                wz_channel = FadingChannel(config["snr_db"],
                                           channel_type=config.get("channel_type", "awgn"),
                                           cdl_kwargs=cdl_kw)
                if args.digital_bits > 0:      # uncoded digital link: quantize -> Gray bits -> QAM -> channel -> hard demap (no FEC, nothing dropped)
                    from digital_channel import DigitalQAMChannel
                    wz_channel = DigitalQAMChannel(config["snr_db"], bits=args.digital_bits, nbps=args.digital_nbps,
                                                   channel_type=config.get("channel_type", "awgn"), cdl_kwargs=cdl_kw,
                                                   group=28 * 56, device=str(device))
                    print(f"[SemCom] wz2cam DIGITAL link: {args.digital_bits} bit/real, {2 ** args.digital_nbps}-QAM, no channel coding", flush=True)
                wz_params = dict(thr=cfg2["thr"], recv_thr=cfg2["recv_thr"],
                                 route_thr=args.route_thr, k_calm=args.k_calm, k_dist=args.k_dist,
                                 k_fixed=args.k_fixed, mask_mode=cfg2.get("mask_mode", "prev"), mask_ckpt=cfg2.get("mask_ckpt"))
                print(f"[SemCom] conv_wz codec from {args.stage2_ckpt}: "
                      f"W{cfg2['conv_w']}/Dch{cfg2['conv_dch']}/nb{cfg2['conv_nb']} "
                      f"beta={cfg2.get('beta')} thr={cfg2['thr']} recv_thr={cfg2['recv_thr']} "
                      f"route: k={args.k_calm} if changed<= {args.route_thr} else k={args.k_dist}")
            elif arch in ("conv", "conv_nested"):
                raise NotImplementedError(
                    f"stage2_ckpt arch='{arch}' is not wired into the server yet; "
                    f"use a conv_wz checkpoint (train_masked_alloc_wz.py) or the legacy path.")
            else:
                # LEGACY: SemComSystem (refinement diffusion) checkpoint.
                system = SemComSystem(config).to(device)
                state = sk.get("system_state", sk)
                missing, unexpected = system.load_state_dict(state, strict=False)
                print(f"[SemCom] LEGACY Stage-2 restored from {args.stage2_ckpt} "
                      f"({len(state)} tensors, {len(missing)} missing, {len(unexpected)} unexpected)")
                system.eval()
        else:
            print("[SemCom] mode=predict — Stage 2 not loaded; the policy sees z_hat.")

    # Warm the channel up NOW: the CDL channel builds its Sionna model on the first call (~8 s),
    # which would otherwise land inside request 1 and time the client out.
    if args.mode == "dvst":
        t0 = time.perf_counter()
        wz_channel(torch.randn(1, 16, 28, 56, device=device), torch.ones(1, 16, 28, 56, device=device))
        print(f"[SemCom] channel warm-up {time.perf_counter() - t0:.1f}s", flush=True)
    elif wz_channel is not None:
        t0 = time.perf_counter()
        wz_channel(torch.randn(1, (max(args.k_fixed, 1) * 28 * 56) if args.mode == "wz2cam" else 4 * 28 * 28, device=device))
        print(f"[SemCom] channel warm-up {time.perf_counter() - t0:.1f}s", flush=True)

    pipe = SemComPipeline(config, vae, ctrl_world, system, device, args.mode,
                          codec=codec, wz_channel=wz_channel, wz_params=wz_params, dvst=dvst)
    pipe.dvst_gop = args.dvst_gop
    pipe.pose_meta = pose_meta if args.mode in ("predict", "nochannel", "full", "wz2cam") else None
    return pipe


# ---------------------------------------------------------------------------
#  TCP server  (protocol identical to openvla_server.py, plus "episode")
# ---------------------------------------------------------------------------

def _send(conn, obj: dict):
    payload = json.dumps(obj).encode()
    conn.sendall(len(payload).to_bytes(4, "big") + payload)


def _recv_all(sock, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        c = sock.recv(min(65536, n - got))
        if not c:
            raise ConnectionError("policy server disconnected")
        chunks.append(c)
        got += len(c)
    return b"".join(chunks)


class PolicyClient:
    """
    Persistent TCP client to a policy server (openvla_server.py / vla_server.py).

    Speaks the same framed-JSON protocol the ROS bridge uses, so any existing
    policy server works unmodified — the only difference is that the image we
    send is the reconstructed x~_t rather than the raw observation.
    """

    def __init__(self, host: str, port: int, jpeg_quality: int = 95):
        self.jpeg_quality = jpeg_quality
        self._seq = 0
        print(f"[SemCom] Connecting to policy server at {host}:{port} …")
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((host, port))
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("[SemCom] Policy server connected.")

    def predict(self, img_rgb: np.ndarray, instruction: str,
                passthrough_b64: str | None = None, extra: dict | None = None) -> list:
        """
        passthrough_b64 : the client's original JPEG, forwarded byte-for-byte.

        Only valid when the pipeline did NOT modify the image (bypass mode).
        Re-encoding an unchanged frame would put it through JPEG a second time
        — measured at 0.73/255 mean abs change — which would make the bypass
        control merely close to the old two-process path instead of identical
        to it.
        """
        if passthrough_b64 is not None:
            jpeg_b64 = passthrough_b64
        else:
            buf = io.BytesIO()
            Image.fromarray(img_rgb).save(buf, format="JPEG", quality=self.jpeg_quality)
            jpeg_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        self._seq += 1
        req = {
            "seq":         self._seq,
            "jpeg_b64":    jpeg_b64,
            "instruction": instruction,
            "unnorm_key":  "franka_isaac",
        }
        req.update(extra or {})          # client's state / unnorm_key (SO-101) override the Franka default
        payload = json.dumps(req).encode()
        self.sock.sendall(len(payload).to_bytes(4, "big") + payload)
        n = int.from_bytes(_recv_all(self.sock, 4), "big")
        reply = json.loads(_recv_all(self.sock, n))
        if reply.get("status") != "ok":
            print(f"[SemCom] policy error: {reply.get('message')}", flush=True)
            return [0.0] * 7
        return reply["action"]

    def predict_multi(self, imgs: dict, instruction: str, passthrough: dict | None = None,
                      extra: dict | None = None):
        """Multi-camera request ({camera id: image}) for a policy such as PI0Fast.  The policy server reads
        `images_b64` (cam1 = lowest id).  passthrough = the client's original per-camera JPEGs, forwarded
        byte-for-byte (bypass mode)."""
        if passthrough is not None:
            images_b64 = passthrough
        else:
            images_b64 = {}
            for cam, img in imgs.items():
                buf = io.BytesIO()
                Image.fromarray(img).save(buf, format="JPEG", quality=self.jpeg_quality)
                images_b64[str(cam)] = base64.b64encode(buf.getvalue()).decode("utf-8")
        self._seq += 1
        req = {"seq": self._seq, "images_b64": images_b64,
               "instruction": instruction, "unnorm_key": "franka_isaac"}
        req.update(extra or {})          # client's state / unnorm_key (SO-101) override the Franka default
        payload = json.dumps(req).encode()
        self.sock.sendall(len(payload).to_bytes(4, "big") + payload)
        n = int.from_bytes(_recv_all(self.sock, 4), "big")
        reply = json.loads(_recv_all(self.sock, n))
        if reply.get("status") != "ok":
            print(f"[SemCom] policy error: {reply.get('message')}", flush=True)
            return [0.0] * 7
        return reply["action"]


def run_server(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Config overrides
    for key, val in [("snr_db", args.snr_db), ("channel_type", args.channel),
                     ("D_jscc", args.D_jscc), ("num_history", args.num_history),
                     ("ctrl_world_n_steps", args.ctrl_world_n_steps),
                     ("noise_level_second", args.noise_level_second)]:
        if val is not None:
            CONFIG[key] = val
    # K>1 needs future actions the receiver does not have: to predict z_t..z_{t+K-1}
    # the world model is conditioned on a_t..a_{t+K-1}, but the policy emits one
    # action at a time from images this loop has not rendered yet.  The offline
    # rollouts read those actions from the recorded demo, which deployment cannot.
    # K=1 is therefore the deployable default; K>1 is allowed for comparison
    # against the offline numbers, with the future slots repeating the last action.
    if args.mode == "wz2cam":                 # the 2-cam chunk-30 predictor: 6 history slots, 6 future slots, stride 5
        args.num_pred, args.history_stride = 6, 5
        CONFIG["num_history"] = 6
    CONFIG["num_pred"]       = args.num_pred
    CONFIG["clip_length"]    = CONFIG["num_history"] + CONFIG["num_pred"]
    CONFIG["history_stride"] = args.history_stride
    CONFIG["reanchor"]       = args.reanchor
    CONFIG["clean_history"]  = args.clean_history
    CONFIG["refine_disagreement_gate"] = args.disagree_gate
    if args.clean_history:
        print("[SemCom] clean_history=ON — Ctrl-World sees TRUE latents. DIAGNOSTIC ONLY, "
              "not a deployable configuration; numbers from this run are an upper bound.")

    print(f"[SemCom] mode={args.mode}  snr={CONFIG['snr_db']}dB  "
          f"channel={CONFIG.get('channel_type')}  D_jscc={CONFIG['D_jscc']}")
    print(f"[SemCom] num_history={CONFIG['num_history']}  num_pred={CONFIG['num_pred']}  "
          f"stride={args.history_stride}  reanchor={args.reanchor}  "
          f"ddim_steps={CONFIG.get('ctrl_world_n_steps')}  "
          f"t''={CONFIG.get('noise_level_second')}")
    if args.num_pred > 1:
        print(f"[SemCom] WARNING: num_pred={args.num_pred} > 1 — the {args.num_pred} future "
              f"action slots repeat the last action, since the policy has not produced "
              f"them yet.  Offline rollouts used the demo's true future actions, so this "
              f"is NOT the same conditioning those numbers were measured under.")
    if args.reanchor > 0:
        span = (CONFIG["num_history"] - 1) * args.history_stride + 1
        print(f"[SemCom] anchors: first {span} frames seeded uncoded, then every "
              f"{args.reanchor} frames.  Anchor frames bypass the channel entirely.")

    t_start  = time.perf_counter()
    pipeline = build_pipeline(args, CONFIG, device)
    pipeline.oracle_history = bool(getattr(args, 'oracle_history', False))
    if args.mode == "wz2cam" and (args.wz_thr is not None or args.wz_recv_thr is not None):
        if args.wz_thr is not None:      pipeline.wz_thr = args.wz_thr            # 0 = send every cell
        if args.wz_recv_thr is not None: pipeline.wz_recv_thr = args.wz_recv_thr  # 0 = z~ = decoded code wherever sent
        print(f"[SemCom] wz2cam thresholds overridden: thr={pipeline.wz_thr} recv_thr={pipeline.wz_recv_thr}", flush=True)

    policy = PolicyClient(args.policy_host, args.policy_port)
    print(f"[SemCom] Ready in {time.perf_counter() - t_start:.1f}s")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.host, args.port))
    sock.listen(1)
    print(f"[SemCom] TCP listening on {args.host}:{args.port}", flush=True)

    n_reqs, total_ms = 0, 0.0
    stage_ms  = {}
    dvst_acc  = []
    prev_act  = None
    warned_no_episode = False

    def handle(conn, addr):
        nonlocal n_reqs, total_ms, prev_act, warned_no_episode
        print(f"[SemCom] Client from {addr}", flush=True)
        with conn:
            while True:
                raw = b""
                while len(raw) < 4:
                    c = conn.recv(4 - len(raw))
                    if not c:
                        return
                    raw += c
                req_len = int.from_bytes(raw, "big")
                chunks, got = [], 0
                while got < req_len:
                    c = conn.recv(min(65536, req_len - got))
                    if not c:
                        return
                    chunks.append(c)
                    got += len(c)

                data = json.loads(b"".join(chunks))
                seq  = data.get("seq", 0)

                # -- episode boundary -------------------------------------- #
                ep = data.get("episode")
                if ep is None:
                    # Warn in EVERY mode, including bypass. Bypass keeps no
                    # history so it is harmless here — but bypass is precisely
                    # the run used to validate the protocol, so staying quiet
                    # would let a missing field reach `full` undetected.
                    if not warned_no_episode:
                        harmless = " (harmless in bypass, FATAL in other modes)" \
                                   if args.mode == "bypass" else ""
                        print(f"[SemCom] WARNING: client sent no 'episode' field"
                              f"{harmless}. History will NOT be reset between "
                              f"episodes, so the predictor would condition on "
                              f"frames from the previous scene. The Windows "
                              f"checkout needs commit 196730e "
                              f"(VLAClient.new_episode()).", flush=True)
                        warned_no_episode = True
                elif ep != pipeline.episode:
                    pipeline.episode = ep
                    pipeline.reset()
                    prev_act = None
                    print(f"[SemCom] --- episode {ep}: history reset ---", flush=True)

                # -- in-between frame (wz2cam warm start) ------------------ #
                # {"type": "between", "episode": e, "step": k, "images_b64": {"1": .., "2": ..}}: the observation after k executed
                # steps (k = 5,10,15,20,25 of chunk 0).  Stored for request 1; nothing is predicted and the bridge sends no reply.
                if data.get("type") == "between":
                    try:
                        fr = {kk: np.array(Image.open(io.BytesIO(base64.b64decode(vv))).convert("RGB"), dtype=np.uint8)
                              for kk, vv in (data.get("images_b64") or {}).items()}
                        pipeline.w_between_store[int(data.get("step", -1))] = fr
                        msg = "stored"
                    except Exception as e:
                        msg = f"between frame rejected: {e}"; print(f"[SemCom] {msg}", flush=True)
                    _send(conn, {"seq": seq, "action": [[0.0] * 7], "status": "ok", "message": msg})
                    continue

                # -- disturbance marker ------------------------------------ #
                # Windows tags the frames where it injected a pose/action
                # disturbance. Read it exactly like seq/episode. It changes no
                # data flow — it only labels the frame, so we can (a) log the
                # moment and (b) tag its dump for later analysis of how the
                # channel/refinement behaved on the frames that actually need it.
                disturbed = bool(data.get("disturbed", False))
                if disturbed:
                    print(f"[SemCom] disturbance @ ep{ep} seq{seq}", flush=True)

                try:
                    def _dec(b64):
                        return np.array(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"), dtype=np.uint8)
                    imgs_b64 = data.get("images_b64") or {}
                    if not imgs_b64 and "jpeg_b64_wrist" in data and "jpeg_b64" in data:
                        # so101_runner sends jpeg_b64 (-> cam1) + jpeg_b64_wrist (-> cam2), the same
                        # mapping vla_server applies; keep both views instead of dropping the second.
                        imgs_b64 = {"1": data["jpeg_b64"], "2": data["jpeg_b64_wrist"]}
                    # optional (wz2cam): the 5 in-between frames (steps 5,10,..,25 of the chunk just executed), oldest first,
                    # {"1": [b64 x5], "2": [b64 x5]}.  Sent with request 1 so the predictor starts from a REAL strided history.
                    between_b64 = data.get("between_b64") or {}
                    pipeline.w_between = ({k: [_dec(b) for b in v] for k, v in between_b64.items()}
                                          if (between_b64 and args.mode == "wz2cam") else None)
                    if args.mode == "wz2cam" and pipeline.w_between is None and pipeline.w_n == 1:
                        st = pipeline.w_between_store                   # frames the client streamed during chunk 0
                        want = [5, 10, 15, 20, 25]
                        if all(k in st for k in want):
                            cams = sorted(st[want[0]], key=lambda q: int(q))
                            pipeline.w_between = {c: [st[k][c] for k in want] for c in cams}
                        elif st:
                            print(f"[SemCom] WARNING: got in-between steps {sorted(st)} (need {want}); repeated-anchor start", flush=True)
                    _pr = data.get("pose")
                    pipeline.w_pose_in = np.asarray(_pr, dtype=np.float32).reshape(-1, 12) if _pr else None
                    if pipeline.pose_meta is not None and pipeline.w_pose_in is not None and len(pipeline.w_pose_in) == 1 and pipeline.w_n != 0:
                        # an anchor request (1 pose row) can only start an episode: the client was restarted (its episode counter began again at 1, so no 'episode' change was seen)
                        print("[SemCom] anchor request (1 pose row) while mid-episode: new client run detected, history reset", flush=True)
                        pipeline.reset(); prev_act = None
                    obs_multi = None
                    if len(imgs_b64) > 1 and args.mode in ("sscc", "bypass", "wz2cam", "dvst"):
                        # multi-camera client (e.g. PI0Fast: cameras "1" and "2")
                        ids = sorted(imgs_b64, key=lambda k: int(k))
                        obs_multi = {k: _dec(imgs_b64[k]) for k in ids}
                        obs_rgb = obs_multi[ids[0]]
                    elif "jpeg_b64" in data:
                        obs_rgb = _dec(data["jpeg_b64"])
                    else:                                     # single camera sent only as images_b64
                        obs_rgb = _dec(next(iter(imgs_b64.values())))
                except Exception as e:
                    _send(conn, {"seq": seq, "action": [0.0] * 7,
                                 "status": "error", "message": str(e)})
                    continue

                instr = data.get("instruction", args.instruction)
                fwd = {k: data[k] for k in ("state", "unnorm_key") if k in data}   # SO-101: joint state + its unnorm key

                t0 = time.perf_counter()
                try:
                    x_tilde, timings = pipeline.step(obs_multi if obs_multi else obs_rgb, prev_act)
                except Exception as e:           # a bad request must not kill the server: log it and answer with an error (the client holds position)
                    import traceback; traceback.print_exc()
                    print(f"[SemCom] step failed on request seq={seq}: {e}", flush=True)
                    _send(conn, {"seq": seq, "action": [0.0] * 7, "status": "error", "message": f"step failed: {e}"})
                    continue
                if x_tilde is None:              # SSCC frame lost -> reply with an error; the client applies zero action
                    _send(conn, {"seq": seq, "action": [0.0] * 7, "status": "error", "message": "frame lost on the channel"})
                    prev_act = None; n_reqs += 1
                    if n_reqs % 20 == 0:
                        st = pipeline.sscc_stats
                        print(f"[SemCom] SSCC: {st['symbols'] / max(st['frames'], 1):.0f} REs/frame, "
                              f"{100 * st['lost'] / max(st['frames'], 1):.1f}% frames lost, {100 * st['req_lost'] / max(st['req'], 1):.1f}% requests lost "
                              f"({100 * st['outage'] / max(st['frames'], 1):.1f}% outage), "
                              f"{st['tx'] / max(st['frames'] - st['outage'], 1):.2f} tx/frame", flush=True)
                    continue
                # In bypass the frame is untouched, so forward the client's own
                # bytes and keep the control bit-exact with the 2-process path.
                if obs_multi:
                    action = policy.predict_multi(
                        obs_multi if args.shadow_bypass else x_tilde, instr,
                        passthrough=imgs_b64 if args.mode == "bypass" else None, extra=fwd)
                    x_multi = x_tilde
                    x_tilde = x_tilde[next(iter(x_tilde))]   # first camera, for the dump / debug lines below
                else:
                    action = policy.predict(
                        x_tilde, instr,
                        passthrough_b64=data["jpeg_b64"] if args.mode == "bypass" else None,
                        extra=fwd,
                    )
                prev_act = action
                ms = (time.perf_counter() - t0) * 1000

                if args.dump_dir and n_reqs % args.dump_every == 0:
                    try:
                        os.makedirs(args.dump_dir, exist_ok=True)
                        obs = np.asarray(obs_rgb)
                        rec = np.asarray(x_tilde)
                        if rec.shape != obs.shape:      # bypass forwards the original
                            rec = obs
                        # 3-panel [received | predicted z_hat | reconstructed] when a
                        # prediction exists (full/nochannel modes, non-anchor frames).
                        # At a disturbance z_hat shows the pre-event scene and rec should
                        # show the channel's correction, so the three side by side are the
                        # direct read on whether the Wyner-Ziv channel did its job.
                        panels = [obs]
                        with torch.no_grad():
                            if getattr(pipeline, "last_zhat", None) is not None:
                                pred = pipeline._to_uint8(pipeline.vae.decode(pipeline.last_zhat))
                                if pred.shape == obs.shape:
                                    panels.append(pred)
                        panels.append(rec)
                        pair = np.concatenate(panels, axis=1)
                        if obs_multi and len(obs_multi) > 1:      # second camera: [received | output], saved as *_w.png
                            ids2 = sorted(obs_multi, key=lambda q: int(q))
                            w_in, w_out = np.asarray(obs_multi[ids2[1]]), np.asarray(x_multi[ids2[1]])
                            Image.fromarray(np.concatenate([w_in, w_out], axis=1).astype(np.uint8)).save(
                                os.path.join(args.dump_dir, f"{str(ep) if ep is not None else 'noep'}_{n_reqs:05d}_w.png"))
                        # "_D" marks a disturbed frame, so the frames that stress
                        # the channel are findable with a glob after the run.
                        tag = "_D" if disturbed else ""
                        Image.fromarray(pair.astype(np.uint8)).save(
                            os.path.join(args.dump_dir,
                                         f"{str(ep) if ep is not None else 'noep'}"
                                         f"_{n_reqs:05d}{tag}.png"))
                    except Exception as e:                        # never kill the loop
                        print(f"[SemCom] dump failed: {e}", flush=True)

                if args.log_dir and args.mode in ("wz2cam", "dvst") and obs_multi:
                    try:
                        os.makedirs(args.log_dir, exist_ok=True)
                        ids2 = sorted(obs_multi, key=lambda q: int(q))
                        rec = {f"obs{q}": np.asarray(obs_multi[q]) for q in ids2}
                        rec.update({f"out{q}": np.asarray(x_multi[q]) for q in ids2})
                        rec["action_chunk"] = np.asarray(action, dtype=np.float32)                       # what the policy returned now
                        rec["actions_fed"] = np.asarray(getattr(pipeline, "last_actions", np.zeros((0, 7))), dtype=np.float32)  # sanitised chunk fed to the predictor this request
                        rec.update({f"lat_{kk}": vv for kk, vv in getattr(pipeline, "wz_dbg", {}).items()})
                        np.savez_compressed(os.path.join(args.log_dir, f"{str(ep) if ep is not None else 'noep'}_{n_reqs:05d}.npz"),
                                            seq=seq, **rec)
                    except Exception as e:
                        print(f"[SemCom] log failed: {e}", flush=True)

                for k, v in timings.items():
                    stage_ms[k] = stage_ms.get(k, 0.0) + v * 1000

                if n_reqs == 0:
                    print(f"[DEBUG] image {obs_rgb.shape} mean={obs_rgb.mean():.1f} "
                          f"-> x~ mean={np.asarray(x_tilde).mean():.1f}", flush=True)
                    print(f"[DEBUG] instruction: {instr!r}", flush=True)
                if n_reqs < 3:
                    a0 = action[0] if (len(action) and isinstance(action[0], (list, tuple))) else action   # chunk -> first step
                    print(f"[DEBUG] action{' (chunk of %d, first step)' % len(action) if a0 is not action else ''} = "
                          f"[{', '.join(f'{v:+.4f}' for v in a0)}]", flush=True)

                n_reqs   += 1
                total_ms += ms

                _send(conn, {"seq": seq, "action": action,
                             "exec_horizon": (len(action) if (len(action) and isinstance(action[0], (list, tuple))) else 1),
                             "status": "ok"})

                if args.mode == "sscc" and n_reqs % 20 == 0:
                    st = pipeline.sscc_stats
                    print(f"[SemCom] SSCC: {st['symbols'] / max(st['frames'], 1):.0f} REs/frame, "
                          f"{100 * st['lost'] / max(st['frames'], 1):.1f}% frames lost, {100 * st['req_lost'] / max(st['req'], 1):.1f}% requests lost "
                          f"({100 * st['outage'] / max(st['frames'], 1):.1f}% outage), "
                          f"{st['tx'] / max(st['frames'] - st['outage'], 1):.2f} tx/frame", flush=True)

                if args.mode == "dvst" and pipeline.d_stats:
                    ds = pipeline.d_stats; dvst_acc.append(ds["frac16"])
                    print(f"[SemCom] DVST req {n_reqs}: k/cell {ds['k_mean']:.2f}  frac16 {ds['frac16']:.3f} "
                          f"(mean {sum(dvst_acc) / len(dvst_acc):.3f})  latent mse {ds['mse']:.4f}{'  [intra]' if ds['intra'] else ''}", flush=True)

                if n_reqs % 20 == 0:
                    parts = "  ".join(f"{k}={v / n_reqs:.0f}"
                                      for k, v in sorted(stage_ms.items()))
                    print(f"[SemCom] {n_reqs} reqs  avg={total_ms / n_reqs:.1f} ms"
                          + (f"   [{parts}]" if parts else ""), flush=True)

    try:
        while True:
            conn, addr = sock.accept()
            handle(conn, addr)
    except KeyboardInterrupt:
        print(f"\n[SemCom] Done after {n_reqs} requests.")
    finally:
        sock.close()


def parse_args():
    p = argparse.ArgumentParser(
        description="Online closed-loop SemCom + policy inference server")
    p.add_argument("--mode",
                   choices=["bypass", "vae", "vae_channel", "sscc", "predict", "nochannel", "full", "wz2cam", "dvst"],
                   default="bypass",
                   help="How much of the pipeline to exercise. Start with bypass "
                        "and confirm it reproduces the policy-only success rate. "
                        "predict renders z_hat with NO Stage 2 — the only mode that "
                        "scores Stage 1 alone (nochannel still runs the refinement).")

    # Policy — a separate process (different conda env); start it first.
    p.add_argument("--policy_host", type=str, default="127.0.0.1")
    p.add_argument("--policy_port", type=int, default=5557,
                   help="Where openvla_server.py --serve is listening.")
    p.add_argument("--instruction", type=str,
                   default="pick up the red cube and place it on the tray",
                   help="Fallback when the client sends none.")
    p.add_argument("--clean_history", action="store_true",
                   help="Condition Ctrl-World on TRUE latents instead of reconstructions. "
                        "NOT deployable (the receiver never holds z_t for a coded frame) — "
                        "a diagnostic that removes closed-loop drift, so what remains is "
                        "the channel and refinement alone. Pair with --reanchor 0 so every "
                        "frame actually goes through the channel.")
    p.add_argument("--dump_dir", type=str, default=None,
                   help="Save observation|reconstruction pairs here as PNGs. The policy "
                        "acts on the RIGHT half; if the cube is the wrong colour or absent "
                        "there, the policy never had the information. Off by default.")
    p.add_argument("--log_dir", type=str, default=None,
                   help="wz2cam: save one npz per request (raw frames of every camera, outputs, the policy's action chunk, "
                        "the sanitised actions fed to the predictor, and the latents zt / zhat / z~ / mask / gate).")
    p.add_argument("--dump_every", type=int, default=10,
                   help="Save one pair every N frames when --dump_dir is set.")

    # SemCom checkpoints
    p.add_argument("--stage1_ckpt", type=str,
                   default="outputs/stage1_rollout_ft/stage1_rollout_ep1.pt",
                   help="Ctrl-World weights (action_encoder + unet_cross_attn). Default pairs with "
                        "the conv_wz codec (both use CLEAN history at stride 1; keep --history_stride 1). "
                        "Mismatching the predictor lineage silently breaks the reconstruction.")
    p.add_argument("--stage2_ckpt", type=str,
                   default="outputs/masked_alloc_wz_b1e-4/masked_alloc.pt",
                   help="Stage-2 weights. Auto-detected from cfg['arch']: 'conv_wz' -> current "
                        "ConvWZCodec (conv enc + prior + dec, no refinement); otherwise the legacy "
                        "SemComSystem (refinement diffusion).")
    p.add_argument("--svd_path", type=str, default=None)

    # conv Wyner-Ziv adaptive-rate router (conv_wz checkpoints only; thr/recv_thr come from the ckpt)
    p.add_argument("--route_thr", type=float, default=110.0,
                   help="conv_wz: send k_dist code channels if the changed-cell count exceeds this, "
                        "else k_calm. WZ-clean (uses only z_t, z_{t-1}).")
    p.add_argument("--shadow_bypass", action="store_true",
                   help="wz2cam DIAGNOSTIC: the policy gets the TRUE frames (a normal bypass run) while the predictor/codec run in the "
                        "background and log their error.  Measures the predictor on states a healthy policy visits.")
    p.add_argument("--oracle_history", action="store_true",
                   help="wz2cam DIAGNOSTIC: predict every chunk from TRUE strided history (needs the client to stream the in-between "
                        "frames at steps 5,10,..,25 of EVERY chunk as {'type':'between'} messages); falls back to the loop history if missing.")
    p.add_argument("--dvst_alloc_snr", type=float, default=None, help="dvst: allocate with this SNR's capacity (fixed rate across channel SNR; default: live SNR, rate shrinks as SNR rises)")
    p.add_argument("--dvst_eta_scale", type=float, default=1.0, help="dvst: multiply the rate-allocation factor eta' (rate-matching knob; 0.86 ~ frac16 0.25 for the lam0.01_w4 ckpt)")
    p.add_argument("--dvst_gop", type=int, default=0, help="dvst: GOP size; every N-th request of an episode is intra-coded (1 = every request intra, 0 = only the first)")
    p.add_argument("--dvst_ckpt", type=str, default=None, help="dvst: checkpoint from baselines/dvst/train.py")
    p.add_argument("--k_fixed", type=int, default=2,
                   help="wz2cam: code channels sent per chunk (joint 28x56 grid, so k*1568 reals; 0 = prior only)")
    p.add_argument("--wz_thr", type=float, default=None,
                   help="wz2cam DIAGNOSTIC: override the change-mask threshold from the checkpoint (negative = every cell is sent).")
    p.add_argument("--wz_recv_thr", type=float, default=None,
                   help="wz2cam DIAGNOSTIC: override the receiver gate threshold (negative = z~ is the decoded code on every sent cell).")
    p.add_argument("--k_calm", type=int, default=2,
                   help="conv_wz: code channels transmitted on calm frames (of Dch).")
    p.add_argument("--k_dist", type=int, default=4,
                   help="conv_wz: code channels transmitted on disturbed frames (of Dch).")

    # Channel / pipeline overrides
    p.add_argument("--snr_db",  type=float, default=None)
    p.add_argument("--channel", type=str, default=None,
                   choices=["awgn", "rayleigh", "cdl"])
    p.add_argument("--D_jscc",  type=int, default=None)
    p.add_argument("--digital_bits", type=int, default=0,
                   help="wz2cam: >0 = digital link, quantize each code real to this many bits (Gray) and send over QAM with NO channel coding")
    p.add_argument("--digital_nbps", type=int, default=4, help="bits per QAM symbol for --digital_bits (2=QPSK, 4=16-QAM, 6=64-QAM)")
    p.add_argument("--cdl_model", type=str, default="C", choices=list("ABCDE"),
                   help="3GPP TR-38.901 CDL profile (only when --channel cdl; needs Sionna)")
    p.add_argument("--cdl_delay_spread", type=float, default=100e-9)
    p.add_argument("--cdl_carrier_freq", type=float, default=3.5e9)
    p.add_argument("--cdl_max_speed", type=float, default=3.0)
    p.add_argument("--disagree_gate", action="store_true",
                   help="Legacy refiner checkpoints only: gate_proj head (z_tilde = z_hat + g*delta).")
    p.add_argument("--sscc_codec", default="h264", choices=["h264", "h265"])
    p.add_argument("--sscc_chroma", default="444", choices=["444", "420"],
                   help="chroma format; 4:2:0 smears small coloured objects (the cube), 4:4:4 keeps colour")
    p.add_argument("--sscc_kbps", type=float, default=800.0, help="CBR video bitrate (typical low-res streaming)")
    p.add_argument("--sscc_fps", type=int, default=10, help="control / frame rate")
    p.add_argument("--sscc_gop", type=int, default=10, help="keyframe interval in frames")
    p.add_argument("--sscc_mcs", type=int, default=16,
                   help="FIXED NR MCS index 3-28 (default 16): no link adaptation, same REs/frame at every SNR; -1 = adapt by SNR")
    p.add_argument("--sscc_re_budget", type=int, default=0,
                   help="REs per frame; 0 = exactly one transmission (fixed MCS). With --sscc_mcs -1 use e.g. 8000")
    p.add_argument("--sscc_kf_on_loss", type=int, default=1, choices=[0, 1],
                   help="1 = after a lost camera frame the next frame of that stream is a keyframe (receiver keyframe "
                        "request, RTCP PLI/FIR); 0 = no feedback (damage persists until the next scheduled keyframe)")
    p.add_argument("--sscc_max_tx", type=int, default=1, help="HARQ max transmissions (1 = none; extra tx cost extra REs)")
    p.add_argument("--sscc_bler", type=float, default=0.1, help="TS 38.214 CQI rule: BLER target for MCS selection")
    p.add_argument("--num_history", type=int, default=None)
    p.add_argument("--history_stride", type=int, default=1,
                   help="m: spacing between history slots. Offline, stride 8 cut closed-loop "
                        "latent error from 0.2759 to 0.1639 with no retraining (copy-last-frame "
                        "is 0.287). Must match the stride the Stage-1 checkpoint was fine-tuned "
                        "on — stride_k8 was trained at 8.")
    p.add_argument("--reanchor", type=int, default=0,
                   help="N: send an uncoded frame every N steps, so the receiver holds the true "
                        "latent and drift cannot accumulate past it. 0 = off. Offline, N=16 took "
                        "latent error from 0.1639 to 0.0838. Costs one uncoded frame per N.")
    p.add_argument("--num_pred", type=int, default=1,
                   help="K: frames per Ctrl-World call. 1 is the deployable default. K>1 needs "
                        "future actions the receiver does not have (see run_server) and is only "
                        "meaningful for comparison against the offline rollouts.")
    p.add_argument("--ctrl_world_n_steps", type=int, default=None,
                   help="DDIM steps for Ctrl-World. Dominates per-step latency; "
                        "lower it if requests approach the client timeout.")
    p.add_argument("--noise_level_second", type=int, default=None,
                   help="SDEdit level t''. 0 = single forward pass (configured default).")

    # Network
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=5558,
                   help="TCP port (5558 — avoids clashing with openvla_server on 5557)")
    return p.parse_args()


if __name__ == "__main__":
    run_server(parse_args())
