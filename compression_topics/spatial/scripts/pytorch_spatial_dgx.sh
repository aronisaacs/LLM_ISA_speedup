#!/usr/bin/env bash
# pytorch_spatial: spatial levels 25/40/47 per slot, isolated greedy on kl_greedy's per-slot KL scores, then the tasks.
#   sbatch compression_topics/spatial/scripts/pytorch_spatial_dgx.sh                    # everything
#   sbatch compression_topics/spatial/scripts/pytorch_spatial_dgx.sh --models qwen
# The greedy takes seconds (no GPU); the tasks run one model-task worker per GPU. Resubmitting resumes (task rows in
# results.json are skipped, including those of maps identical to the 10..49 % run's).
# Memory: up to 4 model loads at once (~60-80 GB, estimate); the DGX has ~2 TB, so 200 GB is plenty.
# CPUs: 4 threads per GPU worker.
#SBATCH --job-name=pytorch_spatial
#SBATCH --partition=prod
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=200000
#SBATCH --time=UNLIMITED
#SBATCH --output=logs/pytorch_spatial_%j.out
set -euo pipefail
source /opt/conda/etc/profile.d/conda.sh
conda activate llm_isa_dgx
cd "$HOME/projects/LLM_ISA_speedup"
export HF_HUB_CACHE="$HOME/models/huggingface"
export HF_DATASETS_CACHE="$HOME/datasets/huggingface"
export OMP_NUM_THREADS=4  # one process per GPU
export PYTHONUNBUFFERED=1
echo "Slurm job ${SLURM_JOB_ID:-manual}; GPUs ${CUDA_VISIBLE_DEVICES:-unset}; args: $*"
git log -1 --oneline
python -m unittest unit_tests.test_pytorch_spatial unit_tests.test_spatial_batching unit_tests.test_spatial_algorithms unit_tests.test_storage_contract
python -u compression_topics/spatial/scripts/pytorch_spatial.py "$@"
