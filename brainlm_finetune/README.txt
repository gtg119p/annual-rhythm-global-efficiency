PES_BrainLM_finetune - self-supervised fine-tuning of BrainLM on Kirby (A424, native TR)

Contents
  finetune_brainlm.py        fine-tune (masked reconstruction, mask 0.75) + extract CLS/mean embeddings for all 156 sessions
  kirby_brainlm_input.npz    pix (156 x 424 x 200, Y-ordered A424 parcels, robust-scaled / 5.643), dates, block (0=2009-10,1=2011,2=2012,3=2013), usable (mean FD <= 0.5)
  brainlm_mae/               BrainLM model code (vandijklab/BrainLM); BrainLM_LICENSE = CC-BY-NC-ND 4.0 (weights and code: internal use; do not distribute fine-tuned weights)
  setup_env.sh               one-time: venv + torch + transformers 4.46.3 + download weights (login node)
  run_array.sbatch           Slurm array: folds -1,0,1,2,3, one GPU each

Steps on the cluster
  bash setup_env.sh
  mkdir -p logs
  sbatch --export=MODEL=111M run_array.sbatch
  sbatch --export=MODEL=650M run_array.sbatch     (optional)
Outputs: out/emb_<model>_fold<k>.npz and out/log_<model>_fold<k>.json (validation masked-R2 before/after). Copy the out/ folder back.

From the Windows PC: double-click go_aiau.bat (copies this folder to ~/PES_BrainLM_finetune on aiau via gate.eng.auburn.edu and submits).
Later: double-click fetch_results.bat to copy out/ and logs/ back into this folder.
