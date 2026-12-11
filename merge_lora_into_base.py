"""
Fold the LoRA deltas from checkpoint_epoch7 (pi0fast_5colors_lora_transition)
into the frozen base from checkpoint_epoch5 (pi0fast_5colors_scratch_dagger),
producing one clean, standalone full_weights.pt with no LoRA structure --
so the next DAgger round can full-finetune or LoRA-finetune from a single
consolidated checkpoint instead of stacking a second adapter on the first.

Math: LoRALinear computes  x @ weight.T + bias + scale * (x @ lora_A.T) @ lora_B.T
                          = x @ (weight + scale * lora_B @ lora_A).T + bias
so merging is: weight += scale * (lora_B @ lora_A), then drop lora_A/lora_B.
This reproduces pi0fast_server.py's exact LoRA architecture (Q/K/V/O +
lm_head, rank 16) so the loaded tensors line up by shape and name.
"""
import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from server.pi0fast_server import _mock_groot

_mock_groot()
from lerobot.policies.pi0_fast.modeling_pi0_fast import PI0FastPolicy

_ap = argparse.ArgumentParser()
_ap.add_argument("--base", default="/scratch/sinyu104/outputs/pi0fast_5colors_scratch_dagger/checkpoint_epoch5")
_ap.add_argument("--lora", default="/scratch/sinyu104/outputs/pi0fast_5colors_lora_transition/checkpoint_epoch7")
_ap.add_argument("--out",  default="/scratch/sinyu104/outputs/pi0fast_5colors_merged_epoch5_lora7")
_args = _ap.parse_args()
BASE_CKPT, LORA_CKPT, OUT_DIR = _args.base, _args.lora, _args.out

# Load the base model on CPU (same monkeypatch pi0fast_server.py uses to avoid
# from_pretrained's default .to(cuda) OOM-ing before we're ready to shard).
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
    print("Loading pretrained base (lerobot/pi0fast-base)...", flush=True)
    policy = PI0FastPolicy.from_pretrained("lerobot/pi0fast-base")
finally:
    nn.Module.to = _orig_to

print(f"Loading full weights from {BASE_CKPT}/full_weights.pt ...", flush=True)
full_sd = torch.load(os.path.join(BASE_CKPT, "full_weights.pt"), map_location="cpu")
missing, unexpected = policy.load_state_dict(full_sd, strict=False)
print(f"Base loaded: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
del full_sd

# lerobot's from_pretrained mixes bf16/fp32 internally (vision tower defaults
# to bf16); checkpoint_epoch5's full_weights.pt is entirely fp32 (saved after
# pi0fast_server.py's explicit policy.float()), so cast here too or the
# untouched bf16 tensors silently halve in size and precision in the merge.
policy = policy.float()
print("Cast policy to float32.", flush=True)

class LoRALinear(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        in_f, out_f = linear.in_features, linear.out_features
        self.weight = linear.weight
        self.bias   = getattr(linear, "bias", None)
        self.lora_A = nn.Parameter(torch.randn(rank, in_f) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        self.scale  = alpha / rank
    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        out = out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return out

lora_rank, lora_alpha = 16, 32
pali = policy.model.paligemma_with_expert.paligemma
for layer in pali.model.language_model.layers:
    attn = layer.self_attn
    attn.q_proj = LoRALinear(attn.q_proj, lora_rank, lora_alpha)
    attn.k_proj = LoRALinear(attn.k_proj, lora_rank, lora_alpha)
    attn.v_proj = LoRALinear(attn.v_proj, lora_rank, lora_alpha)
    attn.o_proj = LoRALinear(attn.o_proj, lora_rank, lora_alpha)
pali.lm_head = LoRALinear(pali.lm_head, lora_rank, lora_alpha)
print("LoRA structure injected (Q/K/V/O + lm_head, rank=16).", flush=True)

print(f"Loading LoRA deltas from {LORA_CKPT}/lora_weights.pt ...", flush=True)
lora_sd = torch.load(os.path.join(LORA_CKPT, "lora_weights.pt"), map_location="cpu")
lora_params = {n: p for n, p in policy.named_parameters() if "lora_" in n}
loaded = 0
for k, v in lora_sd.items():
    if k in lora_params:
        lora_params[k].data.copy_(v)
        loaded += 1
print(f"Loaded {loaded}/{len(lora_sd)} LoRA tensors into {len(lora_params)} slots", flush=True)
assert loaded == len(lora_sd) == len(lora_params), \
    f"LoRA tensor count mismatch: loaded={loaded} file={len(lora_sd)} slots={len(lora_params)}"

n_merged = 0
with torch.no_grad():
    for layer in pali.model.language_model.layers:
        attn = layer.self_attn
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(attn, name)
            mod.weight.data += mod.scale * (mod.lora_B @ mod.lora_A)
            n_merged += 1
    pali.lm_head.weight.data += pali.lm_head.scale * (pali.lm_head.lora_B @ pali.lm_head.lora_A)
    n_merged += 1
print(f"Merged {n_merged} LoRA adapters into base weights.", flush=True)

full_sd_merged = {k: v for k, v in policy.state_dict().items() if "lora_" not in k}
os.makedirs(OUT_DIR, exist_ok=True)
torch.save(full_sd_merged, os.path.join(OUT_DIR, "full_weights.pt"))
print(f"Saved merged full_weights.pt -> {OUT_DIR} ({len(full_sd_merged)} tensors)", flush=True)

with open(os.path.join(BASE_CKPT, "norm_stats.json")) as f:
    stats = f.read()
with open(os.path.join(OUT_DIR, "norm_stats.json"), "w") as f:
    f.write(stats)
print("Copied norm_stats.json. DONE.", flush=True)
