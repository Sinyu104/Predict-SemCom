"""
pi0fast_server.py  —  PI0Fast fine-tuning on Franka demonstrations.

Mirrors the structure of vla_server.py but targets lerobot's PI0FastPolicy
instead of OpenVLA.

HDF5 layout (data/<task>/demos.hdf5):
    /episode_N/observations_cam1  (T, 224, 224, 3) uint8
    /episode_N/observations_cam2  (T, 224, 224, 3) uint8
    /episode_N/actions            (T, 7)           float32

Usage
-----
Multi-task fine-tune (all tasks):
    conda activate worldmodel
    python server/pi0fast_server.py \\
        --model_dir /path/to/pi0-fast \\
        --tasks all \\
        --finetune_output outputs/pi0fast_finetuned \\
        --epochs 20 --batch_size 4

Multi-task fine-tune (specific tasks):
    python server/pi0fast_server.py \\
        --model_dir /path/to/pi0-fast \\
        --tasks pick_red_cube_to_tray pick_blue_cube_to_tray \\
        --finetune_output outputs/pi0fast_finetuned

Single-task fine-tune:
    python server/pi0fast_server.py \\
        --model_dir /path/to/pi0-fast \\
        --demo_data data/pick_blue_cube_to_tray/demos.hdf5 \\
        --finetune_output outputs/pi0fast_finetuned \\
        --instruction "pick up the blue cube and place it on the tray"

Fine-tune (action-expert only — less VRAM):
    python server/pi0fast_server.py \\
        --model_dir /path/to/pi0-fast \\
        --tasks all \\
        --finetune_output outputs/pi0fast_finetuned \\
        --freeze_vision --freeze_language

Full fine-tune (all params — like `lerobot-train --policy.type=pi0_fast`):
    python server/pi0fast_server.py \\
        --model_dir /path/to/pi0-fast \\
        --tasks all \\
        --finetune_output outputs/pi0fast_full_finetuned \\
        --full_finetune
    # Needs much more VRAM/host RAM than LoRA (fp32 AdamW: params + 2 moments,
    # ~3x model size, sharded via FSDP). Checkpoints write full_weights.pt.

Fine-tune on demos + DAgger corrections (multi-task only):
    python server/pi0fast_server.py \\
        --model_dir /path/to/pi0-fast \\
        --tasks all \\
        --finetune_output outputs/pi0fast_finetuned \\
        --dagger_episodes_per_task 10
    # Reads data/<task>/dagger.hdf5 each epoch and mixes it with demos.hdf5
    # (its own per-epoch cap, never held out for validation). Repeat with
    # --dagger_files dagger.hdf5 dagger_round1.hdf5 as more rounds accumulate.

Resume from checkpoint:
    python server/pi0fast_server.py \\
        --resume_from outputs/pi0fast_finetuned/checkpoint_epoch5 \\
        --tasks all \\
        --finetune_output outputs/pi0fast_finetuned

Camera keys in the batch default to:
    observation.images.cam1   ←  observations_cam1
    observation.images.cam2   ←  observations_cam2
Override with --cam1_key / --cam2_key to match the pretrained model's config.
"""

import argparse
import json
import os
import re
import sys

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset as TorchDataset, DataLoader
from tqdm import tqdm


# ── Silence lerobot's broken groot module before any lerobot.policies import ─ #

def _mock_groot():
    from unittest.mock import MagicMock
    for mod in [
        "lerobot.policies.groot",
        "lerobot.policies.groot.modeling_groot",
        "lerobot.policies.groot.configuration_groot",
        "lerobot.policies.groot.groot_n1",
    ]:
        sys.modules.setdefault(mod, MagicMock())


# ========================================================================== #
#  Action-chunk tokeniser helper                                              #
# ========================================================================== #

def tokenize_action_chunks(
    action_chunks: torch.Tensor,   # (B, K, action_dim) float32
    policy,
    action_low=None,               # (action_dim,) per-dim min, or None
    action_high=None,              # (action_dim,) per-dim max, or None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert continuous action chunks to FAST token IDs using the tokenisers
    already loaded inside the policy.

    Replicates ActionTokenizerProcessorStep._tokenize_action without the
    full lerobot processor pipeline.

    If action_low/action_high are given, the real action dims are first
    normalised per-dim to [-1, 1] (affine min->-1, max->+1).  This is REQUIRED:
    the FAST tokenizer expects normalised actions; feeding raw values (e.g.
    SO-101 degrees, range ~-80..102) overflows its representable DC range and
    floors anything below ~-6.46, silently destroying strongly-negative targets
    (measured: shoulder_lift/wrist_roll saturated).  Inference must denormalise
    with the SAME stats, which are persisted alongside the checkpoint.

    Returns
    -------
    tokens : (B, max_action_tokens) long
    mask   : (B, max_action_tokens) bool  — True = real token
    """
    max_tokens = policy.config.max_action_tokens
    fast_skip  = policy.config.fast_skip_tokens
    pali_tok   = policy._paligemma_tokenizer
    fast_tok   = policy.action_tokenizer   # AutoProcessor from lerobot/fast-action-tokenizer

    bos_id        = pali_tok.bos_token_id
    action_prefix = torch.tensor(
        pali_tok.encode("Action: ", add_special_tokens=False), dtype=torch.long)
    end_token     = torch.tensor(
        pali_tok.encode("|"), dtype=torch.long)

    # Per-dim affine normalise to [-1, 1] on the REAL dims, BEFORE zero-padding
    # to max_action_dim (the padding dims stay 0 = the [-1,1] midpoint).
    if action_low is not None and action_high is not None:
        lo = torch.as_tensor(action_low, dtype=action_chunks.dtype, device=action_chunks.device)
        hi = torch.as_tensor(action_high, dtype=action_chunks.dtype, device=action_chunks.device)
        action_chunks = 2.0 * (action_chunks - lo) / (hi - lo) - 1.0

    # pi0-fast was trained with actions padded to max_action_dim=32.
    # Tokenizing raw 7-DoF actions produces wrong token IDs vs training distribution.
    max_action_dim = getattr(policy.config, "max_action_dim", 32)
    if action_chunks.shape[-1] < max_action_dim:
        action_chunks = F.pad(
            action_chunks, (0, max_action_dim - action_chunks.shape[-1])
        )  # (B, K, max_action_dim)

    tokens_list, masks_list = [], []
    for i in range(action_chunks.size(0)):
        act_cpu = action_chunks[i : i + 1].cpu()   # (1, K, max_action_dim)
        raw     = fast_tok(act_cpu)                 # list or Tensor

        if not isinstance(raw, torch.Tensor):
            raw = torch.tensor(raw, dtype=torch.long)
        if raw.dim() > 1:
            raw = raw.flatten()

        # Map FAST token IDs → PaliGemma vocabulary space (clamp to prevent neg IDs)
        pali_ids = (pali_tok.vocab_size - 1 - fast_skip - raw.long()).clamp(min=0)

        tok = torch.cat([
            torch.tensor([bos_id], dtype=torch.long),
            action_prefix,
            pali_ids,
            end_token,
        ])

        if len(tok) >= max_tokens:
            tok  = tok[:max_tokens]
            mask = torch.ones(max_tokens, dtype=torch.bool)
        else:
            pad  = max_tokens - len(tok)
            mask = torch.cat([torch.ones(len(tok), dtype=torch.bool),
                               torch.zeros(pad,    dtype=torch.bool)])
            tok  = F.pad(tok, (0, pad), value=0)

        tokens_list.append(tok)
        masks_list.append(mask)

    return torch.stack(tokens_list), torch.stack(masks_list)


# ========================================================================== #
#  Action normalisation stats                                                 #
# ========================================================================== #

def compute_action_stats(dataset):
    """Per-dim [min, max] over ALL actions in the dataset — the FULL range, not a
    per-epoch subset. Works for DemoDataset (actions held in RAM) and
    MultiTaskDemoDataset (scans every episode's actions from disk). Constant dims
    (max==min) get their range widened to 1 to avoid a divide-by-zero at
    normalise time. Returns (low, high) float32 arrays of length action_dim.
    """
    lo = hi = None

    def _upd(a):
        nonlocal lo, hi
        a = np.asarray(a, dtype=np.float64)
        amin, amax = a.min(axis=0), a.max(axis=0)
        lo = amin if lo is None else np.minimum(lo, amin)
        hi = amax if hi is None else np.maximum(hi, amax)

    if getattr(dataset, "_acts", None):                       # DemoDataset (in RAM)
        for a in dataset._acts:
            _upd(a)
    elif hasattr(dataset, "_task_meta"):                      # MultiTaskDemoDataset
        for _instr, train_refs, _lens, _cap in dataset._task_meta:
            by_file = {}
            for hdf5_path, ep_key in train_refs:
                by_file.setdefault(hdf5_path, []).append(ep_key)
            for hdf5_path, ep_keys in by_file.items():
                with h5py.File(hdf5_path, "r") as f:
                    for k in ep_keys:
                        _upd(f[k]["actions"])
    else:
        raise ValueError("compute_action_stats: unsupported dataset type "
                         f"{type(dataset).__name__}")

    rng = hi - lo
    hi = np.where(rng < 1e-6, lo + 1.0, hi)
    return lo.astype(np.float32), hi.astype(np.float32)


def compute_state_stats(dataset):
    """Per-dim [min, max] over ALL observations_state in the train episodes
    (MultiTaskDemoDataset only). NaN/inf entries are ignored for the range and
    counted, so one bad frame cannot poison the stats. Returns
    (low, high, n_nonfinite, n_total)."""
    lo = hi = None
    n_bad = n_tot = 0
    by_file = {}
    for _instr, train_refs, _lens, _cap in dataset._task_meta:
        for hdf5_path, ep_key in train_refs:
            by_file.setdefault(hdf5_path, []).append(ep_key)
    for hdf5_path, ep_keys in by_file.items():
        with h5py.File(hdf5_path, "r") as f:
            for k in ep_keys:
                a = np.asarray(f[k]["observations_state"], dtype=np.float64)
                fin = np.isfinite(a)
                n_bad += int((~fin).sum()); n_tot += a.size
                if not fin.any():
                    continue
                a = np.where(fin, a, np.nan)
                amin, amax = np.nanmin(a, axis=0), np.nanmax(a, axis=0)
                lo = amin if lo is None else np.fmin(lo, amin)
                hi = amax if hi is None else np.fmax(hi, amax)
    rng = hi - lo
    hi = np.where(rng < 1e-6, lo + 1.0, hi)
    return lo.astype(np.float32), hi.astype(np.float32), n_bad, n_tot


def discretize_state(states, state_low, state_high):
    """(B, D) raw joint state -> (B, D) int bins in [0, 255], identical to
    lerobot's Pi0FastPrepareStateTokenizerProcessorStep after min/max
    normalisation to [-1, 1]."""
    s  = np.asarray(states, dtype=np.float64)
    lo = np.asarray(state_low, dtype=np.float64)
    hi = np.asarray(state_high, dtype=np.float64)
    n  = np.clip(2.0 * (s - lo) / (hi - lo) - 1.0, -1.0, 1.0)
    return np.digitize(n, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1


def save_norm_stats(out_dir, action_low, action_high, action_order=None,
                    state_low=None, state_high=None):
    """Persist normalisation stats next to the checkpoint as norm_stats.json, so
    inference (vla_server.py) denormalises with EXACTLY these numbers rather than
    recomputing or hardcoding — a train/infer mismatch reintroduces a silent
    per-dim offset."""
    stats = {
        "action_low":  [float(x) for x in action_low],
        "action_high": [float(x) for x in action_high],
        "normalization": "affine_per_dim_[-1,1]",
    }
    if action_order is not None:
        stats["action_order"] = list(action_order)
    if state_low is not None and state_high is not None:
        stats["state_low"]  = [float(x) for x in state_low]
        stats["state_high"] = [float(x) for x in state_high]
        stats["uses_state"] = True
        stats["state_normalization"] = "affine_per_dim_[-1,1]_then_256_bins"
    with open(os.path.join(out_dir, "norm_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


# ========================================================================== #
#  Language token helper                                                      #
# ========================================================================== #

def build_language_tokens(
    instruction: str,
    state_dim:   int,
    policy,
    batch_size:  int,
    device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Tokenise "Task: <instruction>, State: <zeros>;\n" once and expand to batch.

    Returns (ids, mask) each (B, tokenizer_max_length) long.
    """
    tok_max  = getattr(policy.config, "tokenizer_max_length", 200)
    pali_tok = policy._paligemma_tokenizer

    # Zero state → bin 128 (midpoint of 256 bins over [-1, 1])
    disc      = np.full(state_dim, 128, dtype=int)
    state_str = " ".join(map(str, disc))
    cleaned   = instruction.strip().replace("_", " ").replace("\n", " ")
    prompt    = f"Task: {cleaned}, State: {state_str};\n"

    enc  = pali_tok(prompt, return_tensors="pt", padding="max_length",
                    max_length=tok_max, truncation=True)
    ids  = enc["input_ids"].expand(batch_size, -1).to(device)
    mask = enc["attention_mask"].expand(batch_size, -1).to(device)
    return ids, mask


def build_language_tokens_batch(
    instructions: list[str],
    state_dim:    int,
    policy,
    device,
    states_disc=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Tokenise a list of (possibly different) instructions and stack into a batch.

    Used in multi-task training where each sample has its own instruction.
    Returns (ids, mask) each (B, tokenizer_max_length) long.
    """
    tok_max  = getattr(policy.config, "tokenizer_max_length", 200)
    pali_tok = policy._paligemma_tokenizer
    disc     = np.full(state_dim, 128, dtype=int)
    state_str = " ".join(map(str, disc))

    ids_list, mask_list = [], []
    for i, instr in enumerate(instructions):
        cleaned = instr.strip().replace("_", " ").replace("\n", " ")
        if states_disc is not None:
            state_str = " ".join(map(str, states_disc[i].tolist()))
        prompt  = f"Task: {cleaned}, State: {state_str};\n"
        enc = pali_tok(prompt, return_tensors="pt", padding="max_length",
                       max_length=tok_max, truncation=True)
        ids_list.append(enc["input_ids"])
        mask_list.append(enc["attention_mask"])

    ids  = torch.cat(ids_list,  dim=0).to(device)   # (B, tok_max)
    mask = torch.cat(mask_list, dim=0).to(device)
    return ids, mask


# ========================================================================== #
#  HDF5 demonstration dataset (dual-camera)                                   #
# ========================================================================== #

class DemoDataset(TorchDataset):
    """
    Loads Franka dual-camera demos from demos.hdf5 and yields
    (cam1_img, cam2_img, action_chunk) tuples.

    HDF5 layout:
        /episode_N/observations_cam1  (T, 224, 224, 3) uint8
        /episode_N/observations_cam2  (T, 224, 224, 3) uint8
        /episode_N/actions            (T, 7)           float32

    Each sample is a window starting at frame t:
        cam1_img   : (3, 224, 224) float [0, 1]
        cam2_img   : (3, 224, 224) float [0, 1]
        act_chunk  : (chunk_size, 7) float32
    """

    def __init__(
        self,
        path:         str,
        chunk_size:   int = 50,
        frame_stride: int = 1,
    ):
        self.chunk_size = chunk_size
        self._cam1 = []   # list of (T, H, W, 3) uint8 per episode
        self._cam2 = []
        self._acts = []   # list of (T, 7) float32 per episode
        self.samples = [] # list of (ep_idx, t)

        print(f"[DemoDataset] Loading {path} …")
        with h5py.File(path, "r") as f:
            ep_keys = sorted(f.keys(), key=lambda k: int(k.split("_")[1]))
            for ep_key in ep_keys:
                grp = f[ep_key]
                if "observations_cam1" not in grp or "actions" not in grp:
                    continue
                self._cam1.append(np.array(grp["observations_cam1"]))  # (T,224,224,3)
                self._cam2.append(np.array(grp["observations_cam2"]))
                self._acts.append(np.array(grp["actions"], dtype=np.float32))

        n_eps = len(self._acts)
        for ep_idx, acts in enumerate(self._acts):
            T = len(acts)
            for t in range(0, T - chunk_size, frame_stride):
                self.samples.append((ep_idx, t))

        print(f"[DemoDataset] {n_eps} episodes → {len(self.samples)} samples "
              f"(chunk={chunk_size}, stride={frame_stride})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ep_idx, t = self.samples[idx]

        def to_tensor(arr):
            # arr: (H, W, 3) uint8 → (3, H, W) float [0, 1]
            return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0

        cam1 = to_tensor(self._cam1[ep_idx][t])   # (3, 224, 224)
        cam2 = to_tensor(self._cam2[ep_idx][t])

        chunk = self._acts[ep_idx][t : t + self.chunk_size]  # (K, 7)
        if len(chunk) < self.chunk_size:
            pad   = np.zeros((self.chunk_size - len(chunk), chunk.shape[1]), dtype=np.float32)
            chunk = np.concatenate([chunk, pad], axis=0)
        act_chunk = torch.from_numpy(chunk)                   # (K, 7)

        return cam1, cam2, act_chunk


ALL_TASKS = [
    "pick_red_cube_to_tray",
    "pick_blue_cube_to_tray",
    "pick_yellow_cube_to_tray",
    "pick_orange_cube_to_tray",
    "pick_purple_cube_to_tray",
    "pick_red_cube_to_front_left_corner",
    "pick_red_cube_to_front_right_corner",
    "pick_red_cube_to_back_left_corner",
    "pick_red_cube_to_back_right_corner",
    "pick_leftmost_cube",
    "stack_red_on_blue",
    "stack_blue_on_red",
    "sort_two_cubes",
]


class MultiTaskDemoDataset(torch.utils.data.Dataset):
    """
    Lazy-loading multi-task dataset.

    At init: scans HDF5 metadata only (no pixel data read into RAM).
    Each epoch: call resample(epoch) to randomly pick n_episodes_per_task
                episodes per task — different episodes each epoch.
    __getitem__: reads only the requested frame directly from HDF5 on disk.

    RAM usage: ~zero for data (only frame index metadata).

    Multi-version demo pooling (optional): demo_files lists every filename
    under a task_dir that holds EXPERT demonstrations (e.g.
    ("demos_v1.hdf5", "demos_v2.hdf5") for two separate collection rounds).
    All of them are pooled into ONE combined set of episodes per task BEFORE
    the train/val split, so val_split is applied once across the union —
    avoids any file-boundary bias and keeps one coherent held-out set per
    task regardless of how many rounds contributed to it. Default is the
    single-file ("demos.hdf5",) case, unchanged from before.

    DAgger aggregation (optional): if dagger_episodes_per_task > 0, each
    dagger file under a task_dir is registered as its own pool with its own
    per-epoch cap, mixed alongside demos.hdf5 so every epoch samples from
    both expert demos and on-policy corrections (D <- D u D_new). Mirrors
    openvla_server.py's MultiTaskStepDataset — training on DAgger data ALONE
    there dropped success 45% -> 10% (2026-08, epochs 24/25) because DAgger
    data is failure-states only. DAgger pools are never split for validation
    (see apply_val_split below): they're usually small correction batches,
    and val_loss should track fit to the expert demonstrations.

    Gripper-transition oversampling (optional): if 0 < non_transition_prob < 1,
    a chunk-start position t is ALWAYS kept when a gripper flip
    (|diff(actions[:,6])| > 0.5) occurs within the SHORT window
    [t, t+transition_lookahead) right after t — i.e. only start positions a
    few steps before the close/open event, not merely somewhere within the
    (much longer) chunk_size window that gets fed to the model. All other
    start positions are kept with probability non_transition_prob. This
    rebalances the small fraction of chunks that begin near a grasp event,
    without diluting the effect by counting a transition buried deep inside
    an otherwise-irrelevant 30-step chunk.
    """

    def __init__(
        self,
        task_dirs:          list[str],
        chunk_size:         int = 30,
        n_episodes_per_task: int = 25,
        frame_stride:       int = 1,
        val_split:          float = 0.0,
        val_seed:           int = 0,
        demo_files:         tuple = ("demos.hdf5",),
        dagger_episodes_per_task: int = 0,
        dagger_files:       tuple = ("dagger.hdf5",),
        non_transition_prob: float = 0.0,
        transition_lookahead: int = 16,
        use_state:          bool = False,
        gripper_dim:        int = 6,
        gripper_delta:      float = 0.5,
    ):
        self.use_state           = use_state
        self.gripper_dim         = gripper_dim
        self.gripper_delta       = gripper_delta
        self.chunk_size          = chunk_size
        self.n_episodes_per_task = n_episodes_per_task
        self.frame_stride        = frame_stride
        self.val_split           = val_split
        self.non_transition_prob  = non_transition_prob
        self.transition_lookahead = transition_lookahead

        # Metadata only — no pixel arrays loaded
        self._task_meta  = []   # list of (instruction, train_refs, ep_lengths, n_cap)
                                 # train_refs: list of (hdf5_path, ep_key)
                                 # ep_lengths: {(hdf5_path, ep_key): length}
        self._handles    = {}   # hdf5_path → open h5py.File (opened lazily)
        self.samples     = []   # populated by resample() — training samples only
        self.val_samples = []   # fixed held-out samples, built once here

        def _scan(hdf5_path):
            """Return {ep_key: length} for every usable episode in hdf5_path."""
            with h5py.File(hdf5_path, "r") as f:
                ep_keys = sorted(
                    [k for k in f.keys()
                     if "observations_cam1" in f[k] and "actions" in f[k]
                     and (not use_state or (
                         "observations_state" in f[k]
                         and len(f[k]["observations_state"]) == len(f[k]["actions"])))],
                    key=lambda k: int(k.split("_")[1]),
                )
                return {k: len(f[k]["actions"]) for k in ep_keys}

        for task_dir in task_dirs:
            json_path = os.path.join(task_dir, "task.json")
            existing_demo_files = [f for f in demo_files
                                    if os.path.isfile(os.path.join(task_dir, f))]
            if not existing_demo_files:
                print(f"[MultiTaskDemoDataset] Skipping {task_dir}: "
                      f"none of {demo_files} found")
                continue
            if not os.path.isfile(json_path):
                raise FileNotFoundError(f"task.json not found in {task_dir}")

            with open(json_path) as jf:
                instruction = json.load(jf).get("instruction", "")

            # Pool ALL demo files together (e.g. demos_v1.hdf5 + demos_v2.hdf5
            # from separate collection rounds) into one combined set of
            # episodes, so val_split is applied ONCE across the union rather
            # than separately per file (see class docstring).
            all_refs   = []   # list of (hdf5_path, ep_key)
            ep_lengths = {}   # (hdf5_path, ep_key) -> length
            for fname in demo_files:
                hdf5_path = os.path.join(task_dir, fname)
                if not os.path.isfile(hdf5_path):
                    print(f"[MultiTaskDemoDataset] {task_dir}: no {fname}, skipping")
                    continue
                lengths = _scan(hdf5_path)
                for ep_key, length in lengths.items():
                    ref = (hdf5_path, ep_key)
                    all_refs.append(ref)
                    ep_lengths[ref] = length
                print(f"[MultiTaskDemoDataset] Scanned {hdf5_path}: {len(lengths)} episodes")

            # Episode-level split (not frame-level): chunks within an episode
            # overlap, so splitting by frame would leak near-identical windows
            # into both train and val. Fixed seed independent of the training
            # epoch RNG so the held-out episodes never change across epochs —
            # that's what makes val_loss comparable epoch-to-epoch.
            if val_split > 0 and len(all_refs) > 1:
                shuffled = list(all_refs)
                np.random.default_rng(val_seed).shuffle(shuffled)
                n_val     = max(1, round(len(shuffled) * val_split))
                val_refs  = shuffled[:n_val]
                train_refs = shuffled[n_val:]
            else:
                val_refs, train_refs = [], all_refs

            self._task_meta.append((instruction, train_refs, ep_lengths, n_episodes_per_task))

            for (hdf5_path, ep_key) in val_refs:
                T = ep_lengths[(hdf5_path, ep_key)]
                for t in range(0, T - self.chunk_size, self.frame_stride):
                    self.val_samples.append((hdf5_path, ep_key, t, instruction))

            print(f"[MultiTaskDemoDataset] {task_dir}: pooled {len(all_refs)} episodes "
                  f"across {len(existing_demo_files)} file(s) "
                  f"({len(train_refs)} train / {len(val_refs)} val)  "
                  f"cap={n_episodes_per_task}/epoch")

            # One pool per DAgger generation, each with its own per-epoch cap,
            # so successive collection rounds accumulate instead of the newest
            # round replacing the previous one. Never split for validation
            # (see class docstring) — DAgger pools stay entirely in train.
            if dagger_episodes_per_task > 0:
                for fname in dagger_files:
                    hdf5_path = os.path.join(task_dir, fname)
                    if not os.path.isfile(hdf5_path):
                        print(f"[MultiTaskDemoDataset] {task_dir}: no {fname}, skipping that pool")
                        continue
                    lengths = _scan(hdf5_path)
                    refs_d       = [(hdf5_path, k) for k in lengths]
                    ep_lengths_d = {(hdf5_path, k): v for k, v in lengths.items()}
                    self._task_meta.append(
                        (instruction, refs_d, ep_lengths_d, dagger_episodes_per_task))
                    print(f"[MultiTaskDemoDataset] Scanned {hdf5_path}: "
                          f"{len(lengths)} episodes  cap={dagger_episodes_per_task}/epoch")

        print(f"[MultiTaskDemoDataset] {len(self._task_meta)} pools ready, "
              f"{len(self.val_samples)} fixed validation samples. "
              f"Call resample(epoch) to build the training sample index.")

    def resample(self, epoch: int):
        """Randomly select up to n_cap TRAIN episodes per pool for this epoch."""
        rng = np.random.default_rng(epoch)
        self.samples = []   # (hdf5_path, ep_key, t, instruction)
        for instruction, train_refs, ep_lengths, n_cap in self._task_meta:
            n = min(n_cap, len(train_refs))
            idx = rng.choice(len(train_refs), size=n, replace=False)
            for i in idx:
                hdf5_path, ep_key = train_refs[i]
                T = ep_lengths[(hdf5_path, ep_key)]
                for t in range(0, T - self.chunk_size, self.frame_stride):
                    self.samples.append((hdf5_path, ep_key, t, instruction))

        # Gripper-transition oversampling: keep ALL chunk-starts within
        # transition_lookahead of a gripper flip; keep the rest with
        # prob=non_transition_prob. Checked on a short lookahead right after
        # t, NOT across the full chunk_size window, so a transition buried
        # deep inside an otherwise-irrelevant chunk doesn't count.
        if 0.0 < self.non_transition_prob < 1.0:
            keep = []
            n_transition = 0
            rand_vals = rng.random(len(self.samples))
            grip_cache = {}   # (path, ep_key) -> gripper action column, read once
            for i, (hdf5_path, ep_key, t, instruction) in enumerate(self.samples):
                gk = (hdf5_path, ep_key)
                if gk not in grip_cache:
                    f = self._get_handle(hdf5_path)
                    grip_cache[gk] = np.asarray(
                        f[ep_key]["actions"][:, self.gripper_dim], dtype=np.float32)
                grip = grip_cache[gk][t : t + self.transition_lookahead]
                is_transition = grip.size > 1 and (grip.max() - grip.min()) > self.gripper_delta
                if is_transition:
                    keep.append(self.samples[i]); n_transition += 1
                elif rand_vals[i] < self.non_transition_prob:
                    keep.append(self.samples[i])
            self.samples = keep
            print(f"[MultiTaskDemoDataset] non_transition_prob={self.non_transition_prob:.2f}: "
                  f"{n_transition} transition-adjacent kept of {len(self.samples)} total "
                  f"({100*n_transition/max(len(self.samples),1):.1f}% transition-adjacent)")

        n_dagger = sum(1 for s in self.samples
                       if os.path.basename(s[0]).startswith("dagger"))
        extra = (f", {n_dagger} from dagger pools "
                 f"({100*n_dagger/max(len(self.samples),1):.1f}%)") if n_dagger else ""
        print(f"[MultiTaskDemoDataset] Epoch resampled: "
              f"{len(self.samples)} samples from {len(self._task_meta)} pools{extra}")

    def _get_handle(self, hdf5_path: str):
        if hdf5_path not in self._handles:
            self._handles[hdf5_path] = h5py.File(hdf5_path, "r")
        return self._handles[hdf5_path]

    def __len__(self):
        return len(self.samples)

    def _load_sample(self, hdf5_path, ep_key, t, instruction):
        f = self._get_handle(hdf5_path)

        def to_tensor(arr):
            return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0

        cam1 = to_tensor(np.array(f[ep_key]["observations_cam1"][t]))
        cam2 = to_tensor(np.array(f[ep_key]["observations_cam2"][t]))

        chunk = np.array(f[ep_key]["actions"][t : t + self.chunk_size], dtype=np.float32)
        if len(chunk) < self.chunk_size:
            pad   = np.zeros((self.chunk_size - len(chunk), chunk.shape[1]), dtype=np.float32)
            chunk = np.concatenate([chunk, pad], axis=0)
        act_chunk = torch.from_numpy(chunk)

        if self.use_state:
            state = torch.from_numpy(
                np.array(f[ep_key]["observations_state"][t], dtype=np.float32))
            return cam1, cam2, act_chunk, instruction, state
        return cam1, cam2, act_chunk, instruction

    def __getitem__(self, idx):
        return self._load_sample(*self.samples[idx])


class MultiTaskValView(TorchDataset):
    """Fixed held-out view over a MultiTaskDemoDataset's val_samples.

    Separate from the main dataset so DataLoader's __len__/__getitem__ see
    only the validation samples, while resample() keeps mutating the parent's
    training self.samples independently.
    """

    def __init__(self, parent: "MultiTaskDemoDataset"):
        self.parent = parent

    def __len__(self):
        return len(self.parent.val_samples)

    def __getitem__(self, idx):
        return self.parent._load_sample(*self.parent.val_samples[idx])


# ========================================================================== #
#  Fine-tuning                                                                #
# ========================================================================== #

def finetune_pi0fast(args):
    """Fine-tune PI0Fast with FSDP across 4 GPUs (torchrun --nproc_per_node=4).

    FSDP shards model weights + optimizer states across all GPUs:
      - Per GPU weight memory: 3.45B × 4 bytes / 4 GPUs ≈ 3.45 GB  (vs 14 GB with DDP)
      - fp32 throughout: no logit overflow, stable cross-entropy on 257k vocab
      - Gradient checkpointing to further reduce activation memory
    """
    _mock_groot()
    import functools
    import torch.distributed as dist
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP,
        ShardingStrategy,
    )
    from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
    from torch.utils.data.distributed import DistributedSampler
    from lerobot.policies.pi0_fast.modeling_pi0_fast import PI0FastPolicy

    # ── Distributed init ─────────────────────────────────────────────── #
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank       = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if world_size > 1:
        import datetime as _dt
        # 10-min default killed job 5812678 when one rank stalled (slow I/O?)
        dist.init_process_group(backend="nccl", timeout=_dt.timedelta(minutes=60))

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    def log(msg):
        if rank == 0:
            print(msg, flush=True)

    # ── Resolve resume epoch ─────────────────────────────────────────── #
    start_epoch = 0
    if args.resume_from:
        m = re.match(r".*checkpoint_epoch(\d+)$", args.resume_from.rstrip("/"))
        if not m:
            raise ValueError(
                f"--resume_from must point to checkpoint_epochN, got: {args.resume_from!r}"
            )
        start_epoch = int(m.group(1))
        log(f"\n[finetune] Resuming from: {args.resume_from} (epoch {start_epoch})")
    else:
        log(f"\n[finetune] Base model : {args.model_dir}")

    log(f"[finetune] Output     : {args.finetune_output}")
    log(f"[finetune] Rank {rank}/{world_size}  device={device}")

    # ── Load model on CPU ─────────────────────────────────────────────── #
    # lerobot's PI0FastPolicy.__init__ calls self.model.to(config.device), which
    # defaults to CUDA when GPUs are visible. With 4 ranks each loading 13.8 GB
    # fp32, all go OOM on T4s before FSDP can shard.
    # Fix: temporarily redirect any cuda .to() call to cpu during from_pretrained,
    # then let FSDP move only the local shard (~3.45 GB) to GPU after wrapping.
    model_path = args.model_dir   # always load base weights; LoRA loaded separately below
    log(f"[finetune] Loading PI0FastPolicy from {model_path} (on CPU) …")

    import torch.nn as nn
    _orig_to = nn.Module.to
    def _cpu_only_to(self, *args, **kwargs):
        if args:
            try:
                if torch.device(args[0]).type == "cuda":
                    return _orig_to(self, "cpu")
            except Exception:
                pass
        return _orig_to(self, *args, **kwargs)
    nn.Module.to = _cpu_only_to
    try:
        policy = PI0FastPolicy.from_pretrained(model_path)
    finally:
        nn.Module.to = _orig_to
    policy.config.chunk_size     = args.chunk_size
    policy.config.n_action_steps = args.chunk_size
    policy.train()

    cam1_key = args.cam1_key
    cam2_key = args.cam2_key
    log(f"[finetune] Batch image keys: '{cam1_key}', '{cam2_key}'")

    if args.full_finetune:
        # ── Full fine-tune: every parameter trainable, no LoRA ────────── #
        # Mirrors `lerobot-train --policy.type=pi0` / `pi0_fast` semantics
        # (lerobot's own trainer has no LoRA option — it always fine-tunes
        # the whole model). from_pretrained() already leaves requires_grad
        # True everywhere, but set it explicitly so behavior doesn't depend
        # on that default.
        for p in policy.parameters():
            p.requires_grad_(True)
        log("[finetune] Full fine-tune: all parameters trainable "
            "(no LoRA adapters injected).")

        # ── Load full weights from previous checkpoint (if resuming) ──── #
        if args.resume_from:
            full_pt = os.path.join(args.resume_from, "full_weights.pt")
            if os.path.isfile(full_pt):
                resume_sd = torch.load(full_pt, map_location="cpu")
                missing, unexpected = policy.load_state_dict(resume_sd, strict=False)
                log(f"[finetune] Resumed full model weights from {full_pt} "
                    f"(missing={len(missing)}, unexpected={len(unexpected)})")
            else:
                log(f"[finetune] WARNING: no full_weights.pt found at {full_pt}")
    else:
        # ── Load a full-finetune checkpoint as the FROZEN base (optional) ── #
        # Lets a small, targeted LoRA adjustment build on top of a prior full
        # fine-tune (e.g. epoch8) instead of the raw pretrained model — only
        # applies when resume_from has full_weights.pt but no lora_weights.pt
        # (a real LoRA resume, handled below, takes precedence).
        if args.resume_from:
            full_pt = os.path.join(args.resume_from, "full_weights.pt")
            lora_pt_check = os.path.join(args.resume_from, "lora_weights.pt")
            if os.path.isfile(full_pt) and not os.path.isfile(lora_pt_check):
                resume_sd = torch.load(full_pt, map_location="cpu")
                missing, unexpected = policy.load_state_dict(resume_sd, strict=False)
                log(f"[finetune] Loaded FULL weights from {full_pt} as the FROZEN base "
                    f"(missing={len(missing)}, unexpected={len(unexpected)}) — "
                    f"a fresh LoRA adapter will fine-tune a small part on top of it.")
                del resume_sd

        # ── Freeze everything first ───────────────────────────────────── #
        for p in policy.parameters():
            p.requires_grad_(False)

        # ── Apply LoRA (manual, FSDP-compatible) ───────────────────────── #
        # Targets: lm_head + Q/V projections in all transformer layers.
        # Camera views and scene are domain-shifted from pre-training, so the
        # frozen transformer's cross-modal attention needs to adapt — lm_head
        # alone cannot fix poor hidden representations for new visual inputs.
        class LoRALinear(torch.nn.Module):
            def __init__(self, linear, rank, alpha):
                super().__init__()
                in_f, out_f = linear.in_features, linear.out_features
                self.weight = linear.weight
                self.bias   = getattr(linear, "bias", None)
                self.lora_A = torch.nn.Parameter(torch.randn(rank, in_f) * 0.01)
                self.lora_B = torch.nn.Parameter(torch.zeros(out_f, rank))
                self.scale  = alpha / rank

            def forward(self, x):
                out = F.linear(x, self.weight, self.bias)
                out = out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
                return out

        lora_rank, lora_alpha = args.lora_rank, args.lora_rank * 2

        # Q, K, V, O projections + lm_head.
        pali = policy.model.paligemma_with_expert.paligemma
        for layer in pali.model.language_model.layers:
            attn = layer.self_attn
            attn.q_proj = LoRALinear(attn.q_proj, lora_rank, lora_alpha)
            attn.k_proj = LoRALinear(attn.k_proj, lora_rank, lora_alpha)
            attn.v_proj = LoRALinear(attn.v_proj, lora_rank, lora_alpha)
            attn.o_proj = LoRALinear(attn.o_proj, lora_rank, lora_alpha)
        pali.lm_head = LoRALinear(pali.lm_head, lora_rank, lora_alpha)

        # ── Load LoRA weights from previous checkpoint (if resuming an actual LoRA run) ── #
        if args.resume_from:
            lora_pt = os.path.join(args.resume_from, "lora_weights.pt")
            if os.path.isfile(lora_pt):
                resume_sd   = torch.load(lora_pt, map_location="cpu")
                lora_params = {n: p for n, p in policy.named_parameters() if "lora_" in n}
                loaded = sum(
                    1 for k, v in resume_sd.items()
                    if k in lora_params and not lora_params[k].data.copy_(v) is None
                )
                log(f"[finetune] Resumed {loaded} LoRA tensors from {lora_pt}")
            elif not os.path.isfile(os.path.join(args.resume_from, "full_weights.pt")):
                log(f"[finetune] WARNING: no lora_weights.pt found at {lora_pt}")
            # else: resuming from a full-finetune checkpoint (handled above) —
            # fresh randomly-initialized LoRA adapters are expected here.

    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in policy.parameters())
    if args.full_finetune:
        log(f"[finetune] Full fine-tune: {n_train:,} / {n_total:,} trainable "
            f"(100%)  chunk={args.chunk_size}")
    else:
        log(f"[finetune] LoRA rank={args.lora_rank} (Q/K/V/O + lm_head): "
            f"{n_train:,} trainable / {n_total:,} total  "
            f"({100*n_train/n_total:.3f}%)  chunk={args.chunk_size}")

    # lerobot's init mixes bf16/fp32 internally; FSDP requires uniform dtype.
    # Use fp32 throughout: no logit overflow, no NaN, at cost of 2× memory vs fp16.
    # FSDP shards across 4 GPUs: 13.8 GB / 4 = 3.45 GB per GPU → fits T4.
    policy = policy.float()

    # ── Gradient checkpointing before FSDP wrapping ───────────────────── #
    if hasattr(policy.model, 'gradient_checkpointing_enable'):
        policy.model.gradient_checkpointing_enable()
        log("[finetune] Gradient checkpointing enabled.")

    # ── FSDP wrap ────────────────────────────────────────────────────── #
    auto_wrap = functools.partial(size_based_auto_wrap_policy, min_num_params=100_000_000)

    # Set the default CUDA device for this rank before FSDP wrapping.
    # FSDP with device_id moves each auto-wrap unit (~100M params, ~400 MB) to
    # GPU one at a time before sharding — never the full 13.8 GB at once.
    # The from_pretrained OOM is prevented by the CPU-load monkey-patch above,
    # so device_id here is safe and correct.
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    if world_size > 1:
        policy = FSDP(
            policy,
            auto_wrap_policy=auto_wrap,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=local_rank,
            use_orig_params=True,
        )
    else:
        policy = policy.to(device)

    log(f"[finetune] FSDP wrapped (fp32). Each GPU holds ~{n_total*4/world_size/1e9:.1f} GB of params.")

    # ── Dataset ──────────────────────────────────────────────────────── #
    if args.tasks:
        task_names = ALL_TASKS if args.tasks == ["all"] else args.tasks
        task_dirs  = [os.path.join(args.data_dir, t) for t in task_names]
        dataset    = MultiTaskDemoDataset(
            task_dirs            = task_dirs,
            chunk_size           = args.chunk_size,
            n_episodes_per_task  = args.episodes_per_task,
            frame_stride         = args.frame_stride,
            val_split            = args.val_split,
            demo_files           = tuple(args.demo_files),
            dagger_episodes_per_task = args.dagger_episodes_per_task,
            dagger_files         = tuple(args.dagger_files),
            non_transition_prob  = args.non_transition_prob,
            transition_lookahead = args.transition_lookahead,
            use_state            = args.use_state,
            gripper_dim          = args.gripper_dim,
            gripper_delta        = args.gripper_delta,
        )
        multi_task = True
        val_dataset = MultiTaskValView(dataset) if args.val_split > 0 else None
        log(f"[finetune] Multi-task: {len(task_names)} tasks, "
            f"{args.episodes_per_task} eps/task per epoch, demo_files={args.demo_files}"
            + (f", val_split={args.val_split}" if args.val_split > 0 else "")
            + (f", dagger={args.dagger_episodes_per_task} eps/task from {args.dagger_files}"
               if args.dagger_episodes_per_task > 0 else "")
            + (f", non_transition_prob={args.non_transition_prob} "
               f"(lookahead={args.transition_lookahead})"
               if args.non_transition_prob > 0 else ""))
    else:
        if args.use_state:
            raise ValueError("--use_state is only implemented for --tasks (multi-task) mode")
        dataset    = DemoDataset(
            path         = args.demo_data,
            chunk_size   = args.chunk_size,
            frame_stride = args.frame_stride,
        )
        multi_task  = False
        val_dataset = None
        if args.val_split > 0:
            log("[finetune] WARNING: --val_split is only implemented for --tasks "
                "(multi-task) mode; ignoring for this single-task run.")
        if args.dagger_episodes_per_task > 0:
            log("[finetune] WARNING: --dagger_episodes_per_task is only implemented "
                "for --tasks (multi-task) mode; ignoring for this single-task run.")
        if args.non_transition_prob > 0:
            log("[finetune] WARNING: --non_transition_prob is only implemented "
                "for --tasks (multi-task) mode; ignoring for this single-task run.")

    # ── Action normalisation stats (per-dim min/max over the FULL dataset) ── #
    # The FAST tokenizer needs actions in ~[-1,1]; raw values overflow it and floor
    # negatives at ~-6.46 (destroying strongly-negative targets). Compute per-dim
    # min/max over EVERY episode (not a per-epoch subset), normalise targets at
    # tokenise time, and persist the stats with the checkpoint so inference
    # denormalises with exactly these numbers.
    pinned = None
    if args.norm_stats_from:
        # Reuse the base checkpoint's ranges so the token meaning it learned is
        # unchanged; values outside them (e.g. new DAgger extremes) normalise
        # slightly past +/-1 for actions and saturate the 256 state bins.
        with open(args.norm_stats_from) as f:
            pinned = json.load(f)
        action_low  = np.asarray(pinned["action_low"],  dtype=np.float32)
        action_high = np.asarray(pinned["action_high"], dtype=np.float32)
        data_low, data_high = compute_action_stats(dataset)
        log(f"[finetune] Action normalisation PINNED from {args.norm_stats_from}; "
            f"data min/max shown for comparison:")
    else:
        action_low, action_high = compute_action_stats(dataset)
        data_low, data_high = action_low, action_high
    action_dim = len(action_low)
    log(f"[finetune] Action normalisation to [-1,1] (per-dim), action_dim={action_dim}:")
    for d in range(action_dim):
        log(f"           dim{d}: [{action_low[d]:+.4f}, {action_high[d]:+.4f}]"
            f"   data [{data_low[d]:+.4f}, {data_high[d]:+.4f}]")

    state_low = state_high = None
    if args.use_state and pinned is not None:
        if "state_low" not in pinned:
            raise ValueError(f"{args.norm_stats_from} has no state_low/state_high; "
                             "it came from a run without --use_state")
        state_low  = np.asarray(pinned["state_low"],  dtype=np.float32)
        state_high = np.asarray(pinned["state_high"], dtype=np.float32)
        log(f"[finetune] State normalisation PINNED from {args.norm_stats_from}:")
        for d in range(len(state_low)):
            log(f"           dim{d}: [{state_low[d]:+.4f}, {state_high[d]:+.4f}]")
    elif args.use_state:
        state_low, state_high, n_bad, n_tot = compute_state_stats(dataset)
        if len(state_low) != args.state_dim:
            raise ValueError(f"observations_state has {len(state_low)} dims but "
                             f"--state_dim={args.state_dim}")
        log(f"[finetune] State fed into the prompt (observations_state), per-dim "
            f"min/max over train episodes; non-finite entries: {n_bad}/{n_tot}:")
        for d in range(len(state_low)):
            log(f"           dim{d}: [{state_low[d]:+.4f}, {state_high[d]:+.4f}]")

    # ── Optimizer and scheduler ──────────────────────────────────────── #
    total_epochs = start_epoch + args.epochs
    trainable    = [p for p in policy.parameters() if p.requires_grad]
    optimizer    = torch.optim.AdamW(
        trainable, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_epochs, eta_min=args.lr * 0.1,
    )
    if args.resume_from:
        state_path = os.path.join(args.resume_from, "training_state.pt")
        if os.path.isfile(state_path):
            state = torch.load(state_path, map_location="cpu")
            try:
                optimizer.load_state_dict(state["optimizer"])
                # Under FSDP FULL_SHARD, plain optimizer.load_state_dict() does NOT
                # validate per-param shard shapes — a mismatch (e.g. two separately
                # launched jobs sharding the same logical model slightly differently)
                # loads "successfully" here and only crashes later, deep inside
                # optimizer.step()'s Adam math (RuntimeError: size of tensor a != b).
                # Check shapes now, before training starts, so a mismatch falls back
                # to a fresh optimizer instead of burning a training step first.
                for p, st in optimizer.state.items():
                    for key in ("exp_avg", "exp_avg_sq"):
                        if key in st and st[key].shape != p.shape:
                            raise RuntimeError(
                                f"{key} shape {tuple(st[key].shape)} != "
                                f"param shape {tuple(p.shape)} (FSDP shard mismatch)")
                log(f"[finetune] Restored optimizer state from {state_path}")
            except (ValueError, RuntimeError) as e:
                optimizer.state.clear()
                log(f"[finetune] Optimizer state mismatch ({e}) — starting fresh optimizer state")
            # Scheduler state is plain Python scalars (last_epoch, base_lrs) with
            # no FSDP-sharded tensors, so restore it independently of whether the
            # optimizer per-param moment tensors matched above — otherwise a
            # shard mismatch would also wrongly reset the LR schedule to epoch 0.
            scheduler.load_state_dict(state["scheduler"])
            log(f"[finetune] Restored scheduler from {state_path} "
                f"(resuming LR schedule at epoch {state.get('epoch')})")

    # ── Shared batch → loss (used by both the training and validation loops) ── #
    def compute_batch_loss(batch_data):
        states = None
        if multi_task:
            if args.use_state:
                cam1_imgs, cam2_imgs, action_chunks, instructions, states = batch_data
            else:
                cam1_imgs, cam2_imgs, action_chunks, instructions = batch_data
        else:
            cam1_imgs, cam2_imgs, action_chunks = batch_data
            instructions = None

        cam1_imgs     = cam1_imgs.to(device)
        cam2_imgs     = cam2_imgs.to(device)
        action_chunks = action_chunks.to(device)
        B             = cam1_imgs.size(0)

        # raw_policy for tokenizer access (FSDP wraps forward only)
        raw_policy = policy._fsdp_wrapped_module if world_size > 1 else policy
        act_tokens, act_masks = tokenize_action_chunks(
            action_chunks, raw_policy, action_low, action_high)
        act_tokens = act_tokens.to(device)
        act_masks  = act_masks.to(device)

        if multi_task:
            states_disc = (discretize_state(states.numpy(), state_low, state_high)
                           if states is not None else None)
            lang_ids, lang_masks = build_language_tokens_batch(
                list(instructions), args.state_dim, raw_policy, device,
                states_disc=states_disc,
            )
        else:
            lang_ids, lang_masks = build_language_tokens(
                args.instruction, args.state_dim, raw_policy, B, device,
            )

        batch = {
            cam1_key:                              cam1_imgs,
            cam2_key:                              cam2_imgs,
            "observation.language.tokens":         lang_ids,
            "observation.language.attention_mask": lang_masks.bool(),
            "action.tokens":                       act_tokens,
            "action.token_mask":                   act_masks.bool(),
        }
        loss, loss_dict = policy(batch)
        return loss, loss_dict, B

    # ── Bad-sample guard ─────────────────────────────────────────────── #
    # A NaN/inf/absurd action (or state) reaching the FAST tokenizer crashes it
    # (astype(int) -> chr() OverflowError) BEFORE the loss-level NaN check can
    # run. Check the raw batch first; the verdict is all-reduced so every rank
    # skips the same step (FSDP needs all ranks in lockstep).
    lo_t = torch.as_tensor(action_low,  dtype=torch.float32)
    hi_t = torch.as_tensor(action_high, dtype=torch.float32)

    def batch_is_bad(batch_data):
        a = batch_data[2].float()
        a_norm = 2.0 * (a - lo_t) / (hi_t - lo_t) - 1.0
        bad = (not torch.isfinite(a_norm).all()) or bool((a_norm.abs() > 5.0).any())
        if args.use_state:
            st = batch_data[4].float()
            bad = bad or (not torch.isfinite(st).all())
        flag = torch.tensor([1.0 if bad else 0.0], device=device)
        if world_size > 1:
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return flag.item() > 0

    # ── Training loop ────────────────────────────────────────────────── #
    os.makedirs(args.finetune_output, exist_ok=True)
    nan_skip_count = 0
    bad_batch_count = 0

    for ep in range(start_epoch, total_epochs):
        if multi_task:
            dataset.resample(ep)

        if world_size > 1:
            sampler = DistributedSampler(
                dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=ep,
            )
            sampler.set_epoch(ep)
            loader = DataLoader(dataset, batch_size=args.batch_size,
                                sampler=sampler, num_workers=0, drop_last=True)
        else:
            loader = DataLoader(dataset, batch_size=args.batch_size,
                                shuffle=True, num_workers=0, drop_last=True)

        policy.train()
        total_loss = 0.0
        n_steps    = 0

        step_bar = tqdm(loader, desc=f"  Epoch {ep+1}/{total_epochs} [r{rank}]",
                        unit="batch", leave=False, disable=(rank != 0))

        for batch_data in step_bar:
            optimizer.zero_grad()
            if batch_is_bad(batch_data):
                bad_batch_count += 1
                log(f"[finetune] WARNING: non-finite/out-of-range action or state in "
                    f"batch (total bad batches skipped={bad_batch_count})")
                continue
            loss, loss_dict, B = compute_batch_loss(batch_data)

            if torch.isnan(loss) or torch.isinf(loss):
                nan_skip_count += 1
                if rank == 0:
                    print(f"[finetune] WARNING: NaN/Inf loss (total skipped={nan_skip_count}), skipping batch",
                          flush=True)
                optimizer.zero_grad()
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_steps    += 1
            if rank == 0:
                step_bar.set_postfix(loss=f"{loss.item():.4f}",
                                     ce=f"{loss_dict.get('ce_loss', 0):.4f}")

        avg_loss = total_loss / max(n_steps, 1)
        scheduler.step()

        # ── Validation: fixed held-out episodes, forward-only ──────────── #
        val_loss_str = ""
        if val_dataset is not None and len(val_dataset) > 0:
            policy.eval()
            if world_size > 1:
                val_sampler = DistributedSampler(
                    val_dataset, num_replicas=world_size, rank=rank,
                    shuffle=False, drop_last=False,
                )
                val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                                        sampler=val_sampler, num_workers=0)
            else:
                val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                                        shuffle=False, num_workers=0)

            val_loss_sum = torch.zeros(1, device=device)
            val_count    = torch.zeros(1, device=device)
            with torch.no_grad():
                for batch_data in val_loader:
                    if batch_is_bad(batch_data):
                        continue
                    v_loss, _, v_B = compute_batch_loss(batch_data)
                    if not (torch.isnan(v_loss) or torch.isinf(v_loss)):
                        val_loss_sum += v_loss.item() * v_B
                        val_count    += v_B

            if world_size > 1:
                dist.all_reduce(val_loss_sum, op=dist.ReduceOp.SUM)
                dist.all_reduce(val_count,    op=dist.ReduceOp.SUM)
            avg_val_loss = (val_loss_sum / val_count.clamp(min=1)).item()
            val_loss_str = f"  val_loss={avg_val_loss:.4f}"
            policy.train()

        log(f"[finetune] Epoch {ep+1}/{total_epochs}  "
            f"loss={avg_loss:.4f}{val_loss_str}  lr={scheduler.get_last_lr()[0]:.2e}  "
            f"nan_skipped={nan_skip_count}  bad_batches={bad_batch_count}")

        # ── Checkpoint: save LoRA weights only (rank 0) ──────────────── #
        if world_size > 1:
            from torch.distributed.fsdp import StateDictType, FullStateDictConfig
            save_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(policy, StateDictType.FULL_STATE_DICT, save_cfg):
                full_sd = policy.state_dict()
        else:
            full_sd = policy.state_dict()

        if rank == 0:
            ckpt_dir = os.path.join(args.finetune_output, f"checkpoint_epoch{ep+1}")
            os.makedirs(ckpt_dir, exist_ok=True)
            if args.full_finetune:
                torch.save(full_sd, os.path.join(ckpt_dir, "full_weights.pt"))
                log(f"[finetune] Checkpoint → {ckpt_dir}  ({len(full_sd)} tensors, full model)")
            else:
                lora_sd = {k: v for k, v in full_sd.items() if "lora_" in k}
                torch.save(lora_sd, os.path.join(ckpt_dir, "lora_weights.pt"))
                log(f"[finetune] Checkpoint → {ckpt_dir}  ({len(lora_sd)} LoRA tensors, incl. lm_head)")
            torch.save(
                {"optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(),
                 "epoch":     ep + 1},
                os.path.join(ckpt_dir, "training_state.pt"),
            )
            # Persist the normalisation stats WITH the checkpoint (inference reads
            # them from here to denormalise — must match what tokenisation used).
            save_norm_stats(ckpt_dir, action_low, action_high,
                            state_low=state_low, state_high=state_high)
            # Every epoch's checkpoint is kept (not rotated out) so a run that
            # overfits partway through can fall back to an earlier, better
            # epoch via the val_loss curve rather than only having whatever
            # epoch the job happened to stop at.

        if world_size > 1:
            dist.barrier()

    # ── Final save ───────────────────────────────────────────────────── #
    if world_size > 1:
        from torch.distributed.fsdp import StateDictType, FullStateDictConfig
        save_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(policy, StateDictType.FULL_STATE_DICT, save_cfg):
            full_sd = policy.state_dict()
    else:
        full_sd = policy.state_dict()

    if rank == 0:
        if args.full_finetune:
            torch.save(full_sd, os.path.join(args.finetune_output, "full_weights.pt"))
            log(f"\n[finetune] Done. Full model weights → {args.finetune_output}/full_weights.pt")
        else:
            lora_sd = {k: v for k, v in full_sd.items() if "lora_" in k}
            torch.save(lora_sd, os.path.join(args.finetune_output, "lora_weights.pt"))
            log(f"\n[finetune] Done. LoRA weights → {args.finetune_output}/lora_weights.pt")
            log(f"[finetune] Load: replace lm_head with LoRALinear, then load lora_weights.pt")
        save_norm_stats(args.finetune_output, action_low, action_high,
                        state_low=state_low, state_high=state_high)
        log(f"[finetune] Normalisation stats → {args.finetune_output}/norm_stats.json")

    if world_size > 1:
        dist.destroy_process_group()


# ========================================================================== #
#  CLI                                                                        #
# ========================================================================== #

def parse_args():
    p = argparse.ArgumentParser(
        description="PI0Fast fine-tuning on dual-camera Franka demonstrations"
    )

    # Model
    p.add_argument("--model_dir", type=str,
                   default="physical-intelligence/pi0-fast",
                   help="HF hub ID or local path to base PI0Fast weights")
    p.add_argument("--resume_from", type=str, default=None,
                   help="Path to checkpoint_epochN directory to resume from")
    p.add_argument("--finetune_output", type=str,
                   default="outputs/pi0fast_finetuned")

    # Camera keys — override auto-detected keys from model config
    p.add_argument("--cam1_key", type=str, default="observation.images.base_0_rgb",
                   help="Batch key for camera 1 (observations_cam1)")
    p.add_argument("--cam2_key", type=str, default="observation.images.right_wrist_0_rgb",
                   help="Batch key for camera 2 (observations_cam2)")

    # Data — multi-task (--tasks) or single-task (--demo_data)
    p.add_argument("--tasks", nargs="+", default=None,
                   help="Task name(s) or 'all'. Reads data/<task>/demos.hdf5 + task.json. "
                        "Takes precedence over --demo_data when provided.")
    p.add_argument("--data_dir", type=str, default="data",
                   help="Root directory containing per-task data folders (used with --tasks).")
    p.add_argument("--demo_data", type=str,
                   default="data/pick_blue_cube_to_tray/demos.hdf5",
                   help="Single HDF5 file path (single-task mode; ignored when --tasks is set).")
    p.add_argument("--frame_stride", type=int, default=1,
                   help="Sample every Nth frame per episode")
    p.add_argument("--episodes_per_task", type=int, default=25,
                   help="Episodes to sample per task per epoch (lazy resampling)")
    p.add_argument("--demo_files", nargs="+", default=["demos.hdf5"],
                   help="Expert-demo filenames under data/<task>/, pooled together "
                        "into one combined set of episodes per task BEFORE the "
                        "train/val split (e.g. demos_v1.hdf5 demos_v2.hdf5 for two "
                        "separate collection rounds) — val_split is applied once "
                        "across the union, not separately per file. Multi-task "
                        "(--tasks) mode only.")
    p.add_argument("--val_split", type=float, default=0.0,
                   help="Fraction of episodes per task held out for validation "
                        "(episode-level split — whole episodes, not frames, so "
                        "overlapping chunks never leak across the split). "
                        "Multi-task (--tasks) mode only. 0 = no split (default). "
                        "When set, reports val_loss each epoch from a forward-only "
                        "pass over the fixed held-out episodes.")
    p.add_argument("--dagger_episodes_per_task", type=int, default=0,
                   help="If > 0, mix up to this many episodes per epoch from "
                        "data/<task>/dagger.hdf5 (or --dagger_files) into training, "
                        "aggregated with demos.hdf5 rather than replacing it — "
                        "training on DAgger data alone hurts (it's failure-states "
                        "only). Never held out for validation. 0 = off (default). "
                        "Multi-task (--tasks) mode only.")
    p.add_argument("--dagger_files", nargs="+", default=["dagger.hdf5"],
                   help="DAgger filenames under data/<task>/, one pool each (its "
                        "own per-epoch cap), so successive collection rounds "
                        "accumulate (e.g. dagger.hdf5 dagger_round1.hdf5).")
    p.add_argument("--non_transition_prob", type=float, default=0.0,
                   help="If in (0,1), keep ALL chunk-start positions within "
                        "--transition_lookahead steps of a gripper flip, and keep "
                        "other start positions with this probability — rebalances "
                        "the small fraction of chunks that begin near a grasp "
                        "event. Checked on the short lookahead window right after "
                        "each candidate start, not across the whole chunk_size "
                        "span, so a transition buried deep in an otherwise-"
                        "irrelevant chunk doesn't count. 0 = off (default). "
                        "Multi-task (--tasks) mode only.")
    p.add_argument("--gripper_dim", type=int, default=6,
                   help="Action dimension holding the gripper (6 for 7-DoF Franka, "
                        "5 for the 6-DoF SO-101) used by --non_transition_prob.")
    p.add_argument("--gripper_delta", type=float, default=0.5,
                   help="A chunk-start counts as transition-adjacent when the gripper "
                        "action's range (max-min) over the next --transition_lookahead "
                        "steps exceeds this (same units as the action: 0.5 for the "
                        "binary Franka gripper, ~10 degrees for the SO-101).")
    p.add_argument("--transition_lookahead", type=int, default=16,
                   help="Steps after a chunk-start position to scan for a gripper "
                        "flip (action dim 6) when --non_transition_prob is set.")

    # Training
    p.add_argument("--chunk_size",  type=int,   default=10,
                   help="Action chunk length (default 10 matches Stage 1 num_pred)")
    p.add_argument("--epochs",      type=int,   default=20)
    p.add_argument("--batch_size",  type=int,   default=1)
    p.add_argument("--lr",          type=float, default=2.5e-5)
    p.add_argument("--state_dim",   type=int,   default=6,
                   help="Robot state dim for language prompt (constant mid-bin used "
                        "unless --use_state)")
    p.add_argument("--use_state", action="store_true",
                   help="Feed the per-frame /episode_N/observations_state (T, state_dim) "
                        "into the prompt as 256-bin discretised, min/max-normalised "
                        "joint values (\"State: 12 200 ...;\"), instead of a constant. "
                        "Episodes lacking observations_state are skipped. Stats are saved "
                        "in norm_stats.json; inference MUST feed the same state. "
                        "Multi-task (--tasks) mode only.")
    p.add_argument("--norm_stats_from", type=str, default=None,
                   help="Path to a norm_stats.json to reuse instead of recomputing "
                        "action/state min/max from the training data (keeps a resumed "
                        "base's normalisation unchanged when new data widens the range).")
    p.add_argument("--instruction", type=str,
                   default="pick up the blue cube and place it on the tray")

    # LoRA / full fine-tune
    p.add_argument("--lora_rank", type=int, default=16,
                   help="LoRA rank for lm_head fine-tuning (default 16 ≈ 8M params). "
                        "Ignored when --full_finetune is set.")
    p.add_argument("--full_finetune", action="store_true",
                   help="Train every parameter instead of injecting LoRA adapters — "
                        "mirrors `lerobot-train --policy.type=pi0` / `pi0_fast` semantics. "
                        "Needs far more VRAM/host RAM: fp32 AdamW keeps ~3x the model size "
                        "(params + 2 optimizer moments) sharded across GPUs, vs ~0.2% of "
                        "that for LoRA. Checkpoints save full_weights.pt (~13.8GB) instead "
                        "of lora_weights.pt.")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    finetune_pi0fast(args)
