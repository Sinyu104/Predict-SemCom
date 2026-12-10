"""
real_robot/replay_demo_to_server.py  --  Open-loop check of the policy server on RECORDED demos.

No robot, no cameras.  For each chosen episode of the training HDF5 it sends the
recorded frames + state every --stride steps, exactly as so101_runner.py would
(jpeg_b64 = observations_cam1 = wrist, jpeg_b64_wrist = observations_cam2 = top),
and compares the returned chunk with the actions the demonstrator actually took.

What it separates:
  * the policy also returns flat / wrong chunks on its own training data
        -> checkpoint or server problem (wrong weights, stats, unnorm key, decoding)
  * the policy tracks the demos well here but hovers on the real arm
        -> live-input mismatch (camera mapping, lighting, start pose, follower tracking)

Per request it prints the error of the first action and of the whole chunk, and
the "motion" of each chunk (how far the chunk travels from its first step), for
both the prediction and the demo -- a policy that hovers predicts ~0 motion where
the demo moves.

    python real_robot/replay_demo_to_server.py --server_host 10.32.33.49 \
        --hdf5 C:/Users/sinyu104.stu/lerobot/data/pick_blue_cube_paper_box/demos_v3.hdf5 \
        --episodes 0 5 --stride 30
"""
import argparse
import base64
import io
import json
import socket

import h5py
import numpy as np
from PIL import Image

MOTORS = ["pan", "lift", "elbow", "wflex", "wroll", "grip"]


def recv_all(s, n):
    b = b""
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c:
            raise ConnectionError("server disconnected")
        b += c
    return b


def jpg(rgb, q):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=q)
    return base64.b64encode(buf.getvalue()).decode()


def fmt(v):
    return "[" + " ".join(f"{x:6.1f}" for x in v) + "]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server_host", default="10.32.33.49")
    p.add_argument("--server_port", type=int, default=5555)
    p.add_argument("--hdf5", default=r"C:\Users\sinyu104.stu\lerobot\data\pick_blue_cube_paper_box\demos_v3.hdf5")
    p.add_argument("--episodes", type=int, nargs="+", default=[0])
    p.add_argument("--stride", type=int, default=30)
    p.add_argument("--instruction", default="pick up the blue cube and place it in the paper box")
    p.add_argument("--jpeg_quality", type=int, default=85)
    p.add_argument("--swap_cams", action="store_true", help="send cam2 as jpeg_b64 (tests the mapping)")
    p.add_argument("--timeout_s", type=float, default=120)
    args = p.parse_args()

    s = socket.create_connection((args.server_host, args.server_port), timeout=args.timeout_s)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    seq = 0
    f = h5py.File(args.hdf5, "r")
    all_first, all_chunk, motion_pred, motion_demo = [], [], [], []
    for ep in args.episodes:
        g = f[f"episode_{ep}"]
        A, S = g["actions"][:], g["observations_state"][:]
        c1, c2 = g["observations_cam1"], g["observations_cam2"]
        if args.swap_cams:
            c1, c2 = c2, c1
        T = len(A)
        print(f"\n=== episode {ep}: {T} steps ===   joints: {MOTORS}")
        for t in range(0, T - 1, args.stride):
            seq += 1
            req = {"seq": seq, "episode": 10_000 + ep, "instruction": args.instruction,
                   "unnorm_key": "so101", "state": [float(x) for x in S[t]],
                   "jpeg_b64": jpg(c1[t], args.jpeg_quality),
                   "jpeg_b64_wrist": jpg(c2[t], args.jpeg_quality)}
            pl = json.dumps(req).encode()
            s.sendall(len(pl).to_bytes(4, "big") + pl)
            rep = json.loads(recv_all(s, int.from_bytes(recv_all(s, 4), "big")))
            if rep.get("status") != "ok":
                print(f"  t={t:4d}  server error: {rep.get('message')}")
                continue
            P = np.asarray(rep["action"], np.float32).reshape(-1, 6)
            D = A[t:t + len(P)]
            n = len(D)
            e_first = np.abs(P[0] - D[0])
            e_chunk = np.abs(P[:n] - D).mean(0)
            mp = np.abs(P[:n] - P[0]).max(0)          # how far the predicted chunk travels
            md = np.abs(D - D[0]).max(0)              # how far the demo travelled over the same steps
            all_first.append(e_first); all_chunk.append(e_chunk)
            motion_pred.append(mp); motion_demo.append(md)
            print(f"  t={t:4d}  state {fmt(S[t])}")
            print(f"          demo a0 {fmt(D[0])}   pred a0 {fmt(P[0])}   |err a0| max {e_first.max():5.1f}")
            print(f"          chunk motion  demo {fmt(md)}  pred {fmt(mp)}   mean|err| {e_chunk.mean():5.1f}")
    s.close()
    if all_first:
        print("\n=== summary over", len(all_first), "requests ===")
        print("  mean |err| first action per joint:", fmt(np.mean(all_first, 0)))
        print("  mean |err| whole chunk  per joint:", fmt(np.mean(all_chunk, 0)))
        print("  mean chunk motion  demo           :", fmt(np.mean(motion_demo, 0)))
        print("  mean chunk motion  pred           :", fmt(np.mean(motion_pred, 0)))


if __name__ == "__main__":
    main()
