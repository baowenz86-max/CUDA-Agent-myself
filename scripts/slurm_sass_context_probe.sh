#!/usr/bin/env bash
#SBATCH --job-name=sass-context-probe
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium_2gpu
#SBATCH --gres=gpu:A100:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=sass-context-probe-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
limit="${1:?Pass 49152 or 65536}"
case "$limit" in 49152) factor=1.5;; 65536) factor=2.0;; *) echo 'Unsupported probe length'; exit 2;; esac
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
python=.venv-train-ready/.venv/bin/python
data="data/sass_long${limit}_probe_${SLURM_JOB_ID}"
"$python" -u scripts/prepare_sass_long_smoke.py --max-tokens "$limit" --output "$data"
"$python" -u -m torch.distributed.run --standalone --nproc_per_node=2 \
  scripts/train_sass_lora.py --model models/Qwen2.5-Coder-7B-Instruct \
  --data "$data" --output "runs/sass_long${limit}_probe_${SLURM_JOB_ID}" \
  --max-length "$limit" --yarn-factor "$factor" --grad-accum 1 --max-steps 2
