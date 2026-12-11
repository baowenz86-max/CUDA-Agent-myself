#!/usr/bin/env bash
#SBATCH --job-name=sass-40k-epoch1
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium_2gpu
#SBATCH --gres=gpu:A100:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=sass-40k-epoch1-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
# Preserve both scheduler-assigned GPUs for DDP training.
train_python=.venv-train-ready/.venv/bin/python
verify_python=.venv/bin/python
run=runs/sass_lora_40k_epoch1_v1
predictions=runs/sass_lora_40k_epoch1_valid113_v1
evaluation=runs/sass_lora_40k_epoch1_valid113_eval_v1
stage="${1:-train}"
checkpoint="${2:-}"
case "$stage" in train|generate|evaluate) ;; *) echo 'Usage: sbatch SCRIPT [train|generate|evaluate] [CHECKPOINT]'; exit 2;; esac
echo "Started $(date -Is) host=$(hostname) job=$SLURM_JOB_ID stage=$stage"
nvidia-smi
"$train_python" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA/BF16 unavailable"; assert torch.cuda.device_count() == 2, "DDP pipeline requires exactly two visible GPUs"; print("Visible GPUs:", torch.cuda.device_count(), torch.cuda.get_device_name())'
# Check verification prerequisites before spending hours training.
module load cuda/12.6
export CUDA_HOME=/public/app/cuda/12.6
export CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4
export PATH="${SLURM_SUBMIT_DIR}/.venv/bin:$PATH"
"$verify_python" -c 'from torch.utils.cpp_extension import verify_ninja_availability; verify_ninja_availability()'
if [[ "$stage" == train ]]; then
  resume_args=()
  if [[ -n "$checkpoint" ]]; then resume_args=(--resume "$checkpoint"); fi
  "$train_python" -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/train_sass_lora.py \
    --model models/Qwen2.5-Coder-7B-Instruct \
    --data data/sass_cuda_compact_40k_final_v1 --output "$run" \
    --max-length 40960 --yarn-factor 1.25 --grad-accum 8 --epochs 1 "${resume_args[@]}"
fi
# Generation and verification are single-process stages. Keep the first allocated GPU.
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
else
  export CUDA_VISIBLE_DEVICES=0
fi
if [[ "$stage" != evaluate ]]; then
  [[ -f "$run/run_summary.json" ]] || { echo 'Completed training summary missing'; exit 1; }
  "$train_python" -u scripts/generate_sass.py \
    --model models/Qwen2.5-Coder-7B-Instruct --adapter "$run/adapter" \
    --dataset data/sass_cuda_compact_40k_final_v1/valid.jsonl \
    --output "$predictions" --limit 113 --context 40960 --yarn-factor 1.25
fi
"$verify_python" -u scripts/evaluate_sass.py --predictions "$predictions" \
  --results results --output "$evaluation" --python "$verify_python" --resume
echo "Finished $(date -Is). Evaluation: $evaluation/summary.json"
