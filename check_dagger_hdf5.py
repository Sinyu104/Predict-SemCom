"""Sanity-check dagger.hdf5 files: layout, lengths, NaN/inf, black frames, and
range vs a checkpoint's norm_stats.json. Usage:
    python check_dagger_hdf5.py NORM_STATS.json FILE.hdf5 [FILE.hdf5 ...]
"""
import json
import sys

import h5py
import numpy as np

REQUIRED = ["actions", "observations_cam1", "observations_cam2", "observations_state"]

stats = json.load(open(sys.argv[1]))
a_lo, a_hi = np.array(stats["action_low"]), np.array(stats["action_high"])
s_lo, s_hi = np.array(stats["state_low"]), np.array(stats["state_high"])

for path in sys.argv[2:]:
    print(f"\n=== {path}")
    with h5py.File(path, "r") as f:
        eps = list(f.keys())
        lens, issues, acts, states, out_eps, black = [], [], [], [], [], 0
        for k in eps:
            g = f[k]
            missing = [d for d in REQUIRED if d not in g]
            if missing:
                issues.append((k, "missing", missing))
                continue
            T = g["actions"].shape[0]
            lens.append(T)
            for d in REQUIRED[1:]:
                if g[d].shape[0] != T:
                    issues.append((k, d, g[d].shape[0], T))
            for cam in ("observations_cam1", "observations_cam2"):
                if g[cam].shape[1:] != (480, 640, 3):
                    issues.append((k, cam, g[cam].shape))
                sample = g[cam][::50]
                black += int((sample.reshape(len(sample), -1).max(1) == 0).sum())
            a, s = g["actions"][:], g["observations_state"][:]
            acts.append(a); states.append(s)
            n_out = int(((a < a_lo) | (a > a_hi)).any(1).sum())
            if n_out:
                out_eps.append((k, n_out, a.min(0).round(1).tolist(), a.max(0).round(1).tolist()))
        A, S = np.concatenate(acts), np.concatenate(states)
        print(f"episodes {len(eps)}  frames {sum(lens)}  len min/mean/max "
              f"{min(lens)}/{np.mean(lens):.0f}/{max(lens)}")
        print(f"layout/length issues: {len(issues)} {issues[:10]}")
        print(f"non-finite: actions {int((~np.isfinite(A)).sum())}  state {int((~np.isfinite(S)).sum())}")
        print(f"all-black sampled frames (every 50th): {black}")
        print(f"action min {A.min(0).round(1).tolist()}\naction max {A.max(0).round(1).tolist()}")
        print(f"state  min {S.min(0).round(1).tolist()}\nstate  max {S.max(0).round(1).tolist()}")
        print(f"episodes outside base action range: {len(out_eps)}")
        for e in out_eps:
            print("   ", e)
