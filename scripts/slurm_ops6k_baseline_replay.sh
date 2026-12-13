#!/usr/bin/env bash
#SBATCH --job-name=ops6k-baseline-replay
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium_2gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=ops6k-baseline-replay-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the CUDA-Agent project root}"
source_run="${1:?Pass the original baseline output directory}"
limit="${2:-100}"
python="${OPS6K_PYTHON:-.venv/bin/python}"
export CUDA_HOME="${CUDA_HOME:-/public/app/cuda/12.6}"
export PATH="$(cd "$(dirname "$python")" && pwd):$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4 OMP_NUM_THREADS=1
export CC="${CC:-/usr/bin/gcc}" CXX="${CXX:-/usr/bin/g++}" CUDAHOSTCXX="${CUDAHOSTCXX:-/usr/bin/g++}"
exec "$python" -u scripts/replay_ops6k_baseline.py "$source_run" \
    "runs/ops6k_baseline_replay_${SLURM_JOB_ID}" --limit "$limit"
