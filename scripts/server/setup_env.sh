#!/usr/bin/env bash
# Server setup: Miniforge + conda env "hgnn" with the same versions as the development machine.
# Usage (on the server, inside the unpacked project directory):  bash scripts/server/setup_env.sh
# Works without a GPU (e.g. a cheap CPU-only start for installing); the GPU check is then skipped.
# Each download tries the original source first and falls back to mirrors in China.
set -e
cd "$(dirname "$0")/../.."
[ -f /etc/network_turbo ] && source /etc/network_turbo   # academic network acceleration on some rental platforms
TUNA=https://mirrors.tuna.tsinghua.edu.cn
if [ ! -x "$HOME/miniforge3/bin/conda" ]; then
  curl -fsSL --max-time 300 -o /tmp/miniforge.sh \
      https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh ||
    curl -fsSL --max-time 300 -o /tmp/miniforge.sh \
      $TUNA/github-release/conda-forge/miniforge/LatestRelease/Miniforge3-Linux-x86_64.sh
  bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
fi
source "$HOME/miniforge3/bin/activate"
if ! conda env list | grep -q "^hgnn "; then
  timeout 600 conda create -y -q -n hgnn python=3.11 ||
    conda create -y -q -n hgnn python=3.11 --override-channels -c $TUNA/anaconda/cloud/conda-forge
fi
conda activate hgnn
# PyTorch 2.11 with CUDA 12.8 supports Ampere/Hopper (A800, H800) and Blackwell (RTX 5090, RTX PRO 6000)
python -c "import torch; assert torch.__version__.startswith('2.11')" 2>/dev/null ||
  timeout 1200 pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 ||
  pip install -q torch==2.11.0 -f https://mirrors.aliyun.com/pytorch-wheels/cu128/ ||
  pip install -q torch==2.11.0 -i $TUNA/pypi/web/simple   # PyPI build (CUDA 12.8/13; needs driver >= 580)
timeout 1200 pip install -q -r scripts/server/requirements-server.txt ||
  pip install -q -r scripts/server/requirements-server.txt -i $TUNA/pypi/web/simple
python - <<'EOF'
import torch
print("torch", torch.__version__, "CUDA", torch.version.cuda, "| GPU available:", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {p.name}, {p.total_memory / 1e9:.0f} GB")
if torch.cuda.is_available():
    x = torch.randn(2048, 2048, device="cuda"); assert torch.isfinite(x @ x).all()
else:
    print("  no GPU in this start mode: GPU check skipped (run this script again after starting with GPUs)")
EOF
sha256sum -c data_checksums.sha256 --quiet && echo "data checksums OK"
python -m pytest -q tests/ 2>&1 | tail -1
echo "usable CPUs: $(python scripts/server/cpus.py)"
echo "setup done"
