#!/bin/bash
#SBATCH --job-name=check_dagger
#SBATCH --account=def-vincentw
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/sinyu104/logs/%x_%j.out
#SBATCH --error=/scratch/sinyu104/logs/%x_%j.err

# Usage: sbatch slurm_check_dagger.sh blue pink yellow orange
module load gcc opencv/4.12.0 arrow/25.0.0 python/3.12.4
source ~/venv/pi0fast_lerobot/bin/activate
cd /lustre06/project/6041063/sinyu104/Predict-SemCom

files=()
for c in "$@"; do files+=("$SCRATCH/data/pick_${c}_cube_paper_box/dagger.hdf5"); done
python -u check_dagger_hdf5.py \
    $SCRATCH/outputs/pi0fast_so101_4colors_state_full/checkpoint_epoch1/norm_stats.json \
    "${files[@]}"
