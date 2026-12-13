#!/bin/bash
# Array of 5 jobs: fold -1 (all usable sessions) and folds 0-3 (one year block held out). One GPU each.
#SBATCH --job-name=blm_ft
#SBATCH --array=0-4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%A_%a.out
cd "$SLURM_SUBMIT_DIR"
SCR=${SCR:-/aiau011_scratch/$USER/blm}
source "$SCR/blm_env/bin/activate"
FOLDS=(-1 0 1 2 3)
nvidia-smi --query-gpu=name,memory.total --format=csv
python finetune_brainlm.py --model "${MODEL:-111M}" --fold ${FOLDS[$SLURM_ARRAY_TASK_ID]} --weights "$SCR/weights" ${EPOCHS:+--epochs $EPOCHS}
