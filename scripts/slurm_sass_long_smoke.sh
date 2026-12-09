#!/usr/bin/env bash
#SBATCH --job-name=sass-long40k-smoke
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium_2gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=sass-long40k-smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
nvidia-smi
.venv-train-ready/.venv/bin/python -u -m torch.distributed.run \
  --standalone --nproc_per_node=1 scripts/train_sass_lora.py \
  --model models/Qwen2.5-Coder-7B-Instruct --data data/sass_long40k_smoke_v1 \
  --output "runs/sass_long40k_smoke_${SLURM_JOB_ID}" \
  --max-length 40960 --yarn-factor 1.25 --grad-accum 1 --max-steps 2
