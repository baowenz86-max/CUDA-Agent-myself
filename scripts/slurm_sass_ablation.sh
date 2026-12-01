#!/usr/bin/env bash
#SBATCH --job-name=sass-ablation
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium_2gpu
#SBATCH --gres=gpu:A100:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=sass-ablation-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
stage="${1:-generate}"
mode="${2:-sass-binding}"
case "$mode" in sass-binding|binding-only) ;; *) echo 'Invalid input mode'; exit 2;; esac
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
predictions="runs/ablation_valid113_refresh_v1/${mode}"
case "$stage" in
  generate)
    .venv-train-ready/.venv/bin/python -u scripts/generate_sass.py \
      --model models/Qwen2.5-Coder-7B-Instruct \
      --adapter runs/sass_lora_refresh_20261125_v1/adapter \
      --dataset data/sass_cuda_refresh_20261125_final/valid.jsonl \
      --output "$predictions" --limit 113 --input-mode "$mode"
    ;;
  evaluate)
    module load cuda/12.6
    export CUDA_HOME=/public/app/cuda/12.6
    export CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++
    export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4
    export PATH="${SLURM_SUBMIT_DIR}/.venv/bin:$PATH"
    .venv/bin/python -u scripts/evaluate_sass.py \
      --predictions "$predictions" --results results \
      --output "runs/ablation_valid113_refresh_v1/${mode}_eval" \
      --python .venv/bin/python --resume
    ;;
  *) echo 'Use generate or evaluate'; exit 2;;
esac
