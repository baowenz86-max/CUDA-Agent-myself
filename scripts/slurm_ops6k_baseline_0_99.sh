#!/usr/bin/env bash
#SBATCH --job-name=ops6k-baseline-0-99
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium_2gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=ops6k-baseline-0-99-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the CUDA-Agent project root}"
[[ -f main-baseline.py && -d agent_workdir ]] || {
    echo 'main-baseline.py or agent_workdir is missing from the project root' >&2
    exit 2
}

dataset="${1:-datasets/BytedTsinghua-SIA___cuda-agent-ops-6_k/default/0.0.0/44a734c78c947bfcba5189cbfd13f57a6d29a698/cuda-agent-ops-6_k-train.arrow}"
[[ -f "$dataset" ]] || { echo "Dataset file missing: $dataset" >&2; exit 2; }

secrets_file="$HOME/.config/cuda-agent/secrets.env"
[[ -r "$secrets_file" ]] || { echo "Cannot read $secrets_file" >&2; exit 2; }
source "$secrets_file"
export DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:?Set DEEPSEEK_API_KEY in secrets.env}"
export DEEPSEEK_BASE_URL="${DEEPSEEK_BASE_URL:-https://api.deepseek.com}"
export CUDA_AGENT_MODEL=deepseek-flash

python="${OPS6K_PYTHON:-.venv/bin/python}"
export CUDA_HOME="${CUDA_HOME:-/public/app/cuda/12.6}"
export PATH="$(cd "$(dirname "$python")" && pwd):$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4 OMP_NUM_THREADS=1
"$python" -c 'from torch.utils.cpp_extension import verify_ninja_availability; verify_ninja_availability(); print("Ninja preflight passed")'

out="runs/ops6k_baseline_0_99_${SLURM_JOB_ID}"
echo "Tasks 0–99, model=$CUDA_AGENT_MODEL, dataset=$dataset, output=$out"
exec "$python" -u main-baseline.py --dataset "$dataset" \
    --task-start 0 --task-end 99 --output "$out"
