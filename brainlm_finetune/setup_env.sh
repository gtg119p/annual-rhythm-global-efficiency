#!/bin/bash
# One-time setup on the AI@AU head node: Python env + BrainLM weights, both in scratch (not /home).
SCR=${SCR:-/aiau011_scratch/$USER/blm}; mkdir -p "$SCR"
export PIP_CACHE_DIR="$SCR/pipcache"
if [ ! -f "$SCR/blm_env/bin/activate" ]; then
  python3 -m venv "$SCR/blm_env" 2>/dev/null || { rm -rf "$SCR/blm_env"; python3 -m pip install --user virtualenv && python3 -m virtualenv "$SCR/blm_env"; } || exit 1
fi
source "$SCR/blm_env/bin/activate"
ok=0
for i in 1 2 3 4 5; do
  if python -c "import torch" 2>/dev/null; then ok=1; break; fi
  echo "torch install attempt $i"
  pip install --resume-retries 30 --timeout 120 torch --index-url https://download.pytorch.org/whl/cu121 && { ok=1; break; }
  sleep 20
done
[ $ok = 1 ] || { echo "torch install failed"; exit 1; }
for i in 1 2 3; do pip install --resume-retries 30 --timeout 120 "transformers==4.46.3" huggingface_hub safetensors numpy && break; sleep 20; done
python - <<PY || exit 1
from huggingface_hub import snapshot_download
for i in range(5):
    try:
        snapshot_download('vandijklab/brainlm', local_dir='$SCR/weights',
            allow_patterns=['vitmae_111M/config.json','vitmae_111M/pytorch_model.bin','vitmae_650M/config.json','vitmae_650M/pytorch_model.bin'])
        break
    except Exception as e:
        print('weights download retry', i, e)
print('weights ok')
PY
python -c "import torch,transformers;print('torch',torch.__version__,'cuda',torch.version.cuda,'transformers',transformers.__version__)"
