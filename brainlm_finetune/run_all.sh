#!/bin/bash
# Runs on the AI@AU head node: set up env once (in scratch), then submit 111M and 650M fine-tuning arrays.
cd ~/PES_BrainLM_finetune
for d in /aiau011_scratch /aiau001_scratch /aiau010_scratch; do mkdir -p "$d/$USER/blm" 2>/dev/null && { export SCR="$d/$USER/blm"; break; }; done
[ -z "$SCR" ] && { echo "no writable scratch; using home"; export SCR=$HOME/blm_scratch; }
echo "scratch: $SCR"
echo "host: $(hostname)  date: $(date)"
sinfo -o "%P %a %l %D %G" | head -20
if [ ! -f "$SCR/blm_env/bin/activate" ] || [ ! -f "$SCR/weights/vitmae_650M/pytorch_model.bin" ]; then bash setup_env.sh || { echo "SETUP FAILED"; exit 1; }; fi
mkdir -p logs out
# 'general' (4 days) if this account is registered there, otherwise 'defq' (1 h limit)
if sbatch --test-only --partition=general --time=04:00:00 --export=ALL,MODEL=111M run_array.sbatch >/dev/null 2>&1; then
  sbatch --partition=general --time=04:00:00 --export=ALL,MODEL=111M run_array.sbatch
  sbatch --partition=general --time=08:00:00 --export=ALL,MODEL=650M run_array.sbatch
else
  echo "general not available; using defq (1 h limit, 650M at 40 epochs)"
  sbatch --partition=defq --time=01:00:00 --export=ALL,MODEL=111M run_array.sbatch
  sbatch --partition=defq --time=01:00:00 --export=ALL,MODEL=650M,EPOCHS=40 run_array.sbatch
fi
sleep 5; squeue -u "$USER"
