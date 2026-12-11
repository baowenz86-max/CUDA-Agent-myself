#!/usr/bin/env bash
#SBATCH --job-name=sass-64k-pipeline
#SBATCH --partition=Students
#SBATCH --qos=qos_stu_medium_2gpu
#SBATCH --gres=gpu:A100:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=sass-64k-pipeline-%j.log
# all: train -> validation -> test. Model selection is fixed to minimum validation loss.
# valid: train -> validation only. test: evaluate an already completed training run.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from project root}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
train_python=.venv-train-ready/.venv/bin/python
verify_python=.venv/bin/python
run=runs/sass_lora_64k_v1
data=data/sass_cuda_compact_64k_final_v1
stage="${1:-all}"
case "$stage" in all|valid|test) ;; *) echo 'Use all (default), valid, or test'; exit 2;; esac
mkdir -p runs
exec 9>runs/.sass_lora_64k_v1.lock
flock -n 9 || { echo 'Another 64K pipeline is using these output directories'; exit 1; }
trap 'echo "Pipeline stopped at line $LINENO. Fix the cause, then resubmit the same command; existing checkpoints/results are preserved."' ERR
echo "Pipeline v2 started $(date -Is) host=$(hostname) job=$SLURM_JOB_ID stage=$stage"
nvidia-smi
"$train_python" scripts/generate_sass.py --help | grep -- --yarn-factor
"$train_python" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA/BF16 unavailable"; assert torch.cuda.device_count()==2, "Exactly two visible GPUs required"; print("Visible GPUs:", torch.cuda.device_count())'
# Fail before training if verification prerequisites are unavailable.
if type module >/dev/null 2>&1; then module load cuda/12.6; fi
export CUDA_HOME=/public/app/cuda/12.6
export CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=4
export PATH="${SLURM_SUBMIT_DIR}/.venv/bin:${CUDA_HOME}/bin:$PATH"
[[ -x "$CUDA_HOME/bin/nvcc" ]] || { echo 'CUDA 12.6 nvcc missing'; exit 1; }
"$verify_python" -c 'from torch.utils.cpp_extension import verify_ninja_availability; verify_ninja_availability()'
if [[ "$stage" != test && ! -f "$run/run_summary.json" ]]; then
  # Resume only complete Trainer checkpoints; never silently restart an incomplete run.
  checkpoint=$("$train_python" - "$run" <<'PY'
import json
from pathlib import Path
import sys
root=Path(sys.argv[1])
valid=[]
for p in root.glob('checkpoint-*'):
    if not p.name.removeprefix('checkpoint-').isdigit():
        continue
    if all((p/n).is_file() for n in ['trainer_state.json','optimizer.pt','scheduler.pt','adapter_config.json']) and any((p/n).is_file() for n in ['adapter_model.safetensors','adapter_model.bin']):
        state=json.loads((p/'trainer_state.json').read_text())
        valid.append((int(state['global_step']),p))
if valid:
    print(max(valid,key=lambda x:x[0])[1])
elif root.exists() and any(root.iterdir()):
    raise SystemExit('Nonempty training output without resumable checkpoint; inspect/archive it before restarting')
PY
)
  resume_args=()
  if [[ -n "$checkpoint" ]]; then
    echo "Resuming $checkpoint"
    resume_args=(--resume "$checkpoint")
  fi
  "$train_python" -u -m torch.distributed.run --standalone --nproc_per_node=2 scripts/train_sass_lora.py \
    --model models/Qwen2.5-Coder-7B-Instruct --data "$data" --output "$run" \
    --max-length 65536 --yarn-factor 2.0 --grad-accum 8 --epochs 2 "${resume_args[@]}"
fi
[[ -f "$run/run_summary.json" && -f "$run/adapter/adapter_config.json" ]] || { echo 'Completed training/adapter missing'; exit 1; }
# Record the predeclared selection rule. Test outcomes are never used for selection.
"$train_python" - "$run" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); d=json.loads((root/'run_summary.json').read_text())
assert d['arguments']['max_length']==65536 and d['arguments']['yarn_factor']==2.0
assert d['arguments']['epochs']==2 and d['arguments']['grad_accum']==8
selection={'rule':'minimum validation loss during SFT; no test-based selection',
           'best_checkpoint':d['best_checkpoint'],'adapter':str(root/'adapter')}
(root/'selection_protocol.json').write_text(json.dumps(selection,indent=2)+'\n')
print(json.dumps(selection,indent=2))
PY
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
else
  export CUDA_VISIBLE_DEVICES=0
fi
splits=(valid)
if [[ "$stage" == all ]]; then splits=(valid test); fi
if [[ "$stage" == test ]]; then splits=(test); fi
for split in "${splits[@]}"; do
  predictions="runs/sass_lora_64k_${split}113_v1"
  evaluation="runs/sass_lora_64k_${split}113_eval_v1"
  echo "Starting $split generation $(date -Is)"
  "$train_python" -u scripts/generate_sass.py \
    --model models/Qwen2.5-Coder-7B-Instruct --adapter "$run/adapter" \
    --dataset "$data/$split.jsonl" --output "$predictions" --limit 113 \
    --context 65536 --yarn-factor 2.0 --max-new-tokens 8192
  "$verify_python" -u scripts/evaluate_sass.py --predictions "$predictions" \
    --results results --output "$evaluation" --python "$verify_python" --resume
  echo "Completed $split: $evaluation/summary.json $(date -Is)"
done
echo "Pipeline completed $(date -Is)"
