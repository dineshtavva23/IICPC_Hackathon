#!/usr/bin/env bash
# Prepare a Colab or Kaggle GPU session for the GDN kernel challenge.
# Run from the repository root, after cloning:   bash setup/cloud_setup.sh
# It installs only what the session lacks, downloads Qwen3.5-0.8B into the Hugging Face cache, and checks the GPU.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HANDOUT="$ROOT/gdn_kernel_challenge"

echo "== GPU"
if ! command -v nvidia-smi >/dev/null; then
    echo "No NVIDIA GPU visible. Colab: Runtime > Change runtime type > GPU. Kaggle: Settings > Accelerator > GPU T4 x2." >&2
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "== Python packages"
# Colab and Kaggle ship torch with CUDA and Triton; reinstalling torch would waste minutes, so only fill gaps.
python - <<'EOF'
import importlib.util, subprocess, sys
need = [p for p in ("safetensors", "huggingface_hub") if importlib.util.find_spec(p) is None]
if need:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])
import torch
major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
if (major, minor) < (2, 5):
    print(f"torch {torch.__version__} is older than the required 2.5; upgrading", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "torch"])
EOF

python - <<'EOF'
import torch
print("torch", torch.__version__, "| CUDA", torch.version.cuda)
try:
    import triton
    print("triton", triton.__version__)
except ImportError:
    print("triton: NOT INSTALLED (Triton kernels will not run)")
cc = torch.cuda.get_device_capability()
print("GPU", torch.cuda.get_device_name(), "| compute capability", f"sm_{cc[0]}{cc[1]}")
if cc < (7, 0):
    print("WARNING: this GPU is older than Volta. Current Triton does not support it; on Kaggle pick 'GPU T4 x2', not P100.")
elif cc < (8, 0):
    print("NOTE: pre-Ampere GPU (e.g. T4): no bf16 tensor cores. Correctness checks are valid here, but bf16 speed")
    print("      differs a lot from an Ampere/Hopper GPU, so treat speedups as rough until the scoring GPU is known.")
EOF

echo "== nvcc (for CUDA C++ kernels)"
if command -v nvcc >/dev/null; then nvcc --version | tail -1
elif [ -x /usr/local/cuda/bin/nvcc ]; then /usr/local/cuda/bin/nvcc --version | tail -1
else echo "nvcc not found: CUDA C++ kernels need it (set GDN_NVCC); Triton kernels do not."
fi

echo "== Model weights (Qwen/Qwen3.5-0.8B, ~1.75 GB, cached after the first run)"
python - <<'EOF'
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3.5-0.8B"))
EOF

echo "== Ready. Next:"
echo "   cd $HANDOUT && python evaluate.py --baseline --quick"
