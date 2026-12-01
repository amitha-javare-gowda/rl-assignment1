#!/usr/bin/env bash
# One-time setup. On deepdish (GTX 1080, compute capability 6.1) the default PyTorch
# wheel has no kernels for the card, so the CUDA 12.6 build is installed instead.
set -e
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
if command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "1080"; then
  pip uninstall -y torch && pip install torch --index-url https://download.pytorch.org/whl/cu126
fi
python -c "import torch; x=torch.randn(64,64,device='cuda' if torch.cuda.is_available() else 'cpu'); print('torch', torch.__version__, 'device ok:', (x@x).shape)"
python -c "import gymnasium as gym, ale_py; gym.register_envs(ale_py); print('Pong ok', gym.make('ALE/Pong-v5').action_space)"
