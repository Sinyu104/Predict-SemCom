#!/bin/bash
#SBATCH --job-name=pi0fast_so101_dagger_r1_2gpu
#SBATCH --account=def-vincentw
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:2
#SBATCH --mem=160G
#SBATCH --time=3-00:00:00
#SBATCH --output=/scratch/sinyu104/logs/%x_%j.out
#SBATCH --error=/scratch/sinyu104/logs/%x_%j.err

# DAgger round 1. Frozen base = the policy that was on the robot while the
# corrections were recorded: state_full/checkpoint_epoch1 with the transition
# LoRA (checkpoint_epoch2) merged in, exposed as checkpoint_epoch0 so no
# optimizer/LR state is inherited. A fresh rank-16 LoRA trains on demos
# v1+v2+v3 plus every dagger.hdf5 episode (all actions human-provided; DAgger
# pools are train-only, never mixed into val). Same transition oversampling as
# the deployed recipe. Normalisation is pinned to the base's norm_stats.json:
# blue episode_18 (real far-edge reach, shoulder 84 deg / elbow -97 deg)
# would otherwise widen the min/max and rescale every target.
# val_loss is demo-only, so it cannot show the DAgger benefit; compare
# real-robot success vs the deployed checkpoint.

module load gcc opencv/4.12.0 arrow/25.0.0 python/3.12.4
source ~/venv/pi0fast_lerobot/bin/activate

export HF_HOME=$SCRATCH/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HDF5_USE_FILE_LOCKING=FALSE
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000

PROJECT=$HOME/projects/def-vincentw/sinyu104/Predict-SemCom
MODEL=lerobot/pi0fast-base
DATA_DIR=$SCRATCH/data
OUTPUT=$SCRATCH/outputs/pi0fast_so101_dagger_r1_lora_2gpu
RESUME=$SCRATCH/outputs/pi0fast_so101_transition_merged_as_base/checkpoint_epoch0

set -eo pipefail
cd $PROJECT

python -c "import numpy, h5py, torch; print('[job] preflight imports ok')"

echo "[job] Starting at $(date)"
echo "[job] Node: $SLURMD_NODENAME  GPUs: $CUDA_VISIBLE_DEVICES"

MASTER_PORT=$((10000 + SLURM_JOB_ID % 20000))

torchrun --nproc_per_node=2 --master_port=$MASTER_PORT server/pi0fast_server.py \
    --model_dir   $MODEL  \
    --tasks       pick_blue_cube_paper_box pick_pink_cube_paper_box \
                  pick_yellow_cube_paper_box pick_orange_cube_paper_box \
    --data_dir    $DATA_DIR \
    --finetune_output $OUTPUT \
    --resume_from $RESUME \
    --norm_stats_from $RESUME/norm_stats.json \
    --demo_files  demos_v1.hdf5 demos_v2.hdf5 demos_v3.hdf5 \
    --dagger_files dagger.hdf5 \
    --dagger_episodes_per_task 42 \
    --use_state \
    --non_transition_prob 0.4 \
    --transition_lookahead 16 \
    --gripper_dim 5 \
    --gripper_delta 10.0 \
    --episodes_per_task 96  \
    --val_split   0.2       \
    --state_dim   6         \
    --epochs      3         \
    --batch_size  4         \
    --chunk_size  15

echo "[job] Done at $(date)"
