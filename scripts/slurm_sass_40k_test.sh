#!/usr/bin/env bash
#SBATCH --job-name=sass-40k-test
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium_2gpu
#SBATCH --gres=gpu:A100:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=sass-40k-test-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
# Keep first scheduler-assigned device for single-process generation/evaluation.
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
else
  echo "CUDA_VISIBLE_DEVICES missing; check GPU allocation"; exit 1
fi
train_python=.venv-train-ready/.venv/bin/python
verify_python=.venv/bin/python
checkpoint=runs/sass_lora_40k_v1/checkpoint-192
predictions=runs/sass_lora_40k_test113_v1
evaluation=runs/sass_lora_40k_test113_eval_v1
[[ -f "$checkpoint/adapter_config.json" ]] || { echo "Missing adapter: $checkpoint"; exit 1; }
"$train_python" scripts/generate_sass.py --help | grep -- --yarn-factor
module load cuda/12.6
export CUDA_HOME=/public/app/cuda/12.6
export CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4
export PATH="${SLURM_SUBMIT_DIR}/.venv/bin:$PATH"
"$verify_python" -c 'from torch.utils.cpp_extension import verify_ninja_availability; verify_ninja_availability()'
"$train_python" -u scripts/generate_sass.py \
  --model models/Qwen2.5-Coder-7B-Instruct --adapter "$checkpoint" \
  --dataset data/sass_cuda_compact_40k_final_v1/test.jsonl \
  --output "$predictions" --limit 113 --context 40960 --yarn-factor 1.25 --max-new-tokens 8192
"$verify_python" -u scripts/evaluate_sass.py --predictions "$predictions" \
  --results results --output "$evaluation" --python "$verify_python" --resume
printf 'Completed. Results: %s/summary.json\n' "$evaluation"
