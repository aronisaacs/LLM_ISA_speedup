#!/usr/bin/env bash
# pytorch_vector: plain vector compression, levels 25 ... 87.5 % per slot, sequential (joint, lazy) KL greedy
# to 75 %, then the tasks.
#   sbatch compression_topics/vector/scripts/pytorch_vector_dgx.sh                    # everything
#   sbatch compression_topics/vector/scripts/pytorch_vector_dgx.sh --through search   # maps only
#   sbatch compression_topics/vector/scripts/pytorch_vector_dgx.sh --models qwen
#   sbatch compression_topics/vector/scripts/pytorch_vector_dgx.sh --timing 4 --models llama   # timing check
# Resubmitting resumes (the search from state.json, task rows from results.json).
# 3 GPUs (one left free for others; pytorch_spatial may hold 4). 8 CPUs: one process per GPU, GPU-bound.
# Memory: the peak is the 3 simultaneous model loads (~45-60 GB, estimate); 100 GB leaves RAM for gem5 jobs.
#SBATCH --job-name=pytorch_vector
#SBATCH --partition=prod
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=8
#SBATCH --mem=100000
#SBATCH --time=UNLIMITED
#SBATCH --output=logs/pytorch_vector_%j.out
set -euo pipefail
source /opt/conda/etc/profile.d/conda.sh
conda activate llm_isa_dgx
cd "$HOME/projects/LLM_ISA_speedup"
export HF_HUB_CACHE="$HOME/models/huggingface"
export HF_DATASETS_CACHE="$HOME/datasets/huggingface"
export OMP_NUM_THREADS=2  # one process per GPU, mostly GPU-bound
export PYTHONUNBUFFERED=1
echo "Slurm job ${SLURM_JOB_ID:-manual}; GPUs ${CUDA_VISIBLE_DEVICES:-unset}; args: $*"
git log -1 --oneline
python -m unittest unit_tests.test_pytorch_vector unit_tests.test_joint_kl unit_tests.test_storage_contract
python -u compression_topics/vector/scripts/pytorch_vector.py "$@"
