#!/usr/bin/env bash
# One Python environment for both folders, with the versions the results used, then the CPU tests.
#   ./setup.sh [env-dir]        (default: .venv)
# The default torch build needs a recent NVIDIA driver. If torch does not see your GPUs, choose the build for your
# driver (https://pytorch.org) in a new env-dir; the results used CUDA 12.6:
#   TORCH_INDEX=https://download.pytorch.org/whl/cu126 ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"
ENV_DIR="${1:-.venv}"
python3 -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install --upgrade pip
if [ -n "${TORCH_INDEX:-}" ]; then
    pip install "$(grep '^torch==' requirements.txt)" --index-url "$TORCH_INDEX"
fi
pip install -r requirements.txt
(cd checksparse_sparsify && python -m unittest discover -s tests)
python -c "import sys; sys.path.insert(0, 'vector_spatial_quant'); import compression_topics, engine.kv_compress; print('vector_spatial_quant imports: ok')"
if command -v nvidia-smi > /dev/null && ! python -c "import torch; raise SystemExit(not torch.cuda.is_available())"; then
    echo "WARNING: this torch build does not see the GPUs (driver too old for it?): see the top of setup.sh."
fi
echo "ready: source $ENV_DIR/bin/activate"
echo "Llama 3.1 and CodeLlama are gated on Hugging Face: run 'hf auth login' with an account that has access."
