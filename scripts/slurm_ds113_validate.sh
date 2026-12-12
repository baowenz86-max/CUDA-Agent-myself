#!/usr/bin/env bash
#SBATCH --job-name=ds113-validate
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium_2gpu
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=ds113-validate-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"

# Override these on the command line after the batch script if using other paths.
BUNDLE="${DS113_BUNDLE:-runs/sass_ds_test113_bundle}"
GENERATION="${DS113_GENERATION:-runs/deepseek_flash_test113}"
PREDS="${DS113_PREDS:-runs/deepseek_flash_test113_eval_input_v1}"
EVAL="${DS113_EVAL:-runs/deepseek_flash_test113_eval_v1}"
PYTHON="${DS113_PYTHON:-.venv-train-ready/.venv/bin/python}"

export CUDA_HOME="${CUDA_HOME:-/public/app/cuda/12.6}"
export PATH="$CUDA_HOME/bin:$(dirname "$PYTHON"):$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CC="${CC:-/usr/bin/gcc}" CXX="${CXX:-/usr/bin/g++}" CUDAHOSTCXX="${CUDAHOSTCXX:-/usr/bin/g++}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}" MAX_JOBS="${MAX_JOBS:-2}" OMP_NUM_THREADS=1

echo "Started $(date -Is) job=${SLURM_JOB_ID}"
nvidia-smi

# This step is CPU-only and requires all 113 API generations to be present.
"$PYTHON" -u scripts/prepare_sass_api_evaluation.py \
  --bundle "$BUNDLE" --generation "$GENERATION" --output "$PREDS"

# Reuse the established isolated reference replay + compile + differential checks.
"$PYTHON" -u scripts/evaluate_sass.py \
  --predictions "$PREDS" --results "$BUNDLE/reference_tasks" \
  --output "$EVAL" --python "$PYTHON" --timeout 600 --resume

echo "Finished $(date -Is)"
