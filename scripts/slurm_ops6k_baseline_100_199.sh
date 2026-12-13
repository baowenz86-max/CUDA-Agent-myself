#!/usr/bin/env bash
#SBATCH --job-name=ops6k-baseline-100-199
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium_2gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=ops6k-baseline-100-199-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the CUDA-Agent project root}"

dataset="${1:-datasets/BytedTsinghua-SIA___cuda-agent-ops-6_k/default/0.0.0/44a734c78c947bfcba5189cbfd13f57a6d29a698/cuda-agent-ops-6_k-train.arrow}"
python="${OPS6K_PYTHON:-.venv/bin/python}"
[[ -f main-baseline.py && -f agent_workdir/SKILL.md && -f "$dataset" && -x "$python" ]] || {
    echo 'Check main-baseline.py, agent_workdir/SKILL.md, the dataset path, and the Python executable.' >&2
    exit 2
}

secrets_file="$HOME/.config/cuda-agent/secrets.env"
source "$secrets_file"
export DEEPSEEK_API_KEY="${DEEPSEEK_API_KEY:?Set DEEPSEEK_API_KEY in secrets.env}"
export DEEPSEEK_BASE_URL="${DEEPSEEK_BASE_URL:-https://api.deepseek.com}"
export CUDA_AGENT_MODEL=deepseek-flash
export CUDA_AGENT_MAX_TOKENS="${CUDA_AGENT_MAX_TOKENS:-16384}"

export CUDA_HOME="${CUDA_HOME:-/public/app/cuda/12.6}"
export PATH="$(cd "$(dirname "$python")" && pwd):$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4 OMP_NUM_THREADS=1

"$python" - <<'PY'
from pathlib import Path
import torch
from torch.utils.cpp_extension import CUDA_HOME, verify_ninja_availability

verify_ninja_availability()
if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU unavailable")
if not CUDA_HOME or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
    raise SystemExit("CUDA toolkit nvcc unavailable")
print(f"Ninja preflight passed. GPU: {torch.cuda.get_device_name(0)}", flush=True)
PY

out="runs/ops6k_baseline_100_199_${SLURM_JOB_ID}"
mkdir -p runs
mkdir "$out"
echo "Tasks 100–199, model=$CUDA_AGENT_MODEL, max_tokens=$CUDA_AGENT_MAX_TOKENS, dataset=$dataset, output=$out"

# The runner returns 1 when any candidate fails. Collect the records regardless.
runner_exit=0
"$python" -u main-baseline.py --dataset "$dataset" \
    --task-start 100 --task-end 199 --output "$out" || runner_exit=$?

"$python" - "$out" "$runner_exit" "$dataset" <<'PY'
from collections import Counter
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
statuses = Counter()
compiled = 0
missing = []
truncated = []
for index in range(100, 200):
    task = f"task_{index:04d}"
    results = sorted((root / task).glob("*/summary.json"))
    if not results:
        missing.append(task)
        continue
    row = json.loads(results[-1].read_text())
    statuses[row["status"]] += 1
    compiled += row.get("compile") == 0
    if row["status"] == "generation_failed" and "Truncated API response" in row.get("error", ""):
        truncated.append(task)

summary = {
    "task_start": 100,
    "task_end": 199,
    "tasks": 100,
    "recorded": sum(statuses.values()),
    "compiled": compiled,
    "functionally_correct": statuses["success"],
    "statuses": dict(statuses),
    "missing_tasks": missing,
    "truncated_tasks": truncated,
    "model": os.environ["CUDA_AGENT_MODEL"],
    "max_tokens": int(os.environ["CUDA_AGENT_MAX_TOKENS"]),
    "dataset": sys.argv[3],
    "runner_exit": int(sys.argv[2]),
}
formatted = json.dumps(summary, indent=2) + "\n"
temporary = root / "summary.tmp"
temporary.write_text(formatted)
temporary.replace(root / "summary.json")
print(formatted, end="")
sys.exit(1 if missing or summary["runner_exit"] not in (0, 1) else 0)
PY
