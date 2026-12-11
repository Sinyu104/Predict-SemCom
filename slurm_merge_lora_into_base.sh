#!/bin/bash
#SBATCH --job-name=merge_lora_base
#SBATCH --account=def-vincentw
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/sinyu104/logs/%x_%j.out
#SBATCH --error=/scratch/sinyu104/logs/%x_%j.err

# CPU-only: fold LoRA deltas (checkpoint_epoch7) into the full-finetune base
# (checkpoint_epoch5), no GPU needed. 100G mem: loading PI0FastPolicy alone
# OOM'd at 32G in an earlier diagnostic (check_denorm_roundtrip.py), needed
# 80G; this script also briefly holds a second 13.8GB state dict during
# load, so sized up further.

module load gcc opencv/4.12.0 arrow/25.0.0 python/3.12.4
source ~/venv/pi0fast_lerobot/bin/activate
export HF_HOME=$SCRATCH/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd /lustre06/project/6041063/sinyu104/Predict-SemCom
python3 -u merge_lora_into_base.py "$@"
