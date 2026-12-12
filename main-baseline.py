"""Minimal CUDA generation / compile / verify agent."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent


def apply_files(workdir, files):
    required = {'model_new.py', 'kernels/custom_ops.cu', 'kernels/custom_ops_binding.cpp'}
    if not isinstance(files, dict) or not required.issubset(files):
        raise ValueError('Response must contain model_new.py and both custom_ops source files')
    for name, source in files.items():
        path = Path(name)
        allowed = name == 'model_new.py' or (
            len(path.parts) == 2 and path.parts[0] == 'kernels'
            and path.suffix in {'.cu', '.cpp'} and '..' not in path.parts)
        if not allowed or not isinstance(source, str):
            raise ValueError(f'Invalid generated file: {name}')
    for name, source in files.items():
        target = workdir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source)


def run_task(args, reference, key, model, task_id):
    args.output.mkdir(parents=True, exist_ok=True)
    run = args.output / f'task_{task_id:04d}' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    work = run / 'workdir'
    shutil.copytree(ROOT / 'agent_workdir', work,
                    ignore=shutil.ignore_patterns('build', '__pycache__', '*.so', 'results', '.correctness'))
    (work / 'model.py').write_text(reference)
    # Build a clean task workspace before constructing the API prompt.
    (work / 'model_new.py').unlink(missing_ok=True)
    kernels = work / 'kernels'
    if kernels.exists():
        shutil.rmtree(kernels)
    context = {str(p.relative_to(work)): p.read_text() for p in work.rglob('*')
               if p.is_file() and p.suffix in {'.py', '.cpp', '.h', '.cu', '.md'}}
    messages = [
        {'role': 'system', 'content': (
            'Implement ModelNew equivalent to the reference Model using custom CUDA kernels. '
            'Preserve constructor, forward signature and state_dict. Python may only call '
            'cuda_extension for tensor computation. Use current CUDA stream and handle shapes, '
            'strides and dtypes correctly. Do not modify model.py, utils or binding infrastructure. '
            'Return only JSON {"files":{"model_new.py":"complete source",'
            '"kernels/custom_ops.cu":"complete source",'
            '"kernels/custom_ops_binding.cpp":"complete source"}}. '
            'Use the provided REGISTER_BINDING infrastructure.')},
        {'role': 'user', 'content': json.dumps(context)}]
    summary = {'task_id': task_id, 'model': model, 'status': 'generation_failed'}
    try:
        payload = {'model': model, 'messages': messages,
                   'max_tokens': int(os.environ.get('CUDA_AGENT_MAX_TOKENS', '16384'))}
        endpoint = os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com').rstrip('/')
        request = Request(endpoint + '/chat/completions', data=json.dumps(payload).encode(),
                          headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        with urlopen(request, timeout=args.timeout) as response:
            data = json.load(response)
        (run / 'response.json').write_text(json.dumps(data, indent=2))
        choice = data['choices'][0]
        if choice.get('finish_reason') == 'length':
            raise ValueError('Truncated API response; increase CUDA_AGENT_MAX_TOKENS')
        content = choice['message']['content'].strip()
        if content.startswith('```'):
            content = content.split('\n', 1)[1].rsplit('```', 1)[0]
        apply_files(work, json.loads(content)['files'])

        env = os.environ.copy()
        env.pop('DEEPSEEK_API_KEY', None)
        env['CUDA_AGENT_RUN_DIR'] = str((work / '.correctness').resolve())
        for stage in ('compile', 'verification'):
            summary['status'] = f'{stage}_failed'
            print(f'Task {task_id}: {stage}', flush=True)
            with (run / f'{stage}.log').open('w') as log:
                try:
                    result = subprocess.run(
                        [sys.executable, '-m', f'utils.{stage}'], cwd=work, env=env,
                        stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout,
                    )
                    summary[stage] = result.returncode
                except subprocess.TimeoutExpired:
                    log.write(f'\nTimeout after {args.timeout}s\n')
                    summary[stage] = 124
            if summary[stage] != 0:
                break
        else:
            summary['status'] = 'success'
    except Exception as exc:
        summary['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        (run / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f"{summary['status']}: {run}")
    return 0 if summary['status'] == 'success' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='BytedTsinghua-SIA/CUDA-Agent-Ops-6K',
                        help='Hub dataset name, local Arrow, JSON/JSONL, or save_to_disk directory')
    parser.add_argument('--split', default='train')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'datasets')
    parser.add_argument('--task-start', type=int, default=0)
    parser.add_argument('--task-end', type=int, default=None, help='Inclusive; defaults to task-start')
    parser.add_argument('--model-file', type=Path, help='Run one reference file instead of dataset')
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    end = args.task_start if args.task_end is None else args.task_end
    if args.timeout < 1 or args.task_start < 0 or end < args.task_start:
        parser.error('Invalid timeout or task range')
    key = os.environ.get('DEEPSEEK_API_KEY')
    model = os.environ.get('CUDA_AGENT_MODEL')
    if not key or not model:
        parser.error('Set DEEPSEEK_API_KEY and CUDA_AGENT_MODEL')
    if args.model_file:
        return run_task(args, args.model_file.read_text(), key, model, args.task_start)
    from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
    path = Path(args.dataset)
    if path.suffix == '.arrow' and path.is_file():
        dataset = Dataset.from_file(str(path))
    elif path.suffix in {'.json', '.jsonl'} and path.is_file():
        dataset = load_dataset('json', data_files=str(path), split='train')
    elif path.is_dir():
        dataset = load_from_disk(str(path))
        if isinstance(dataset, DatasetDict):
            dataset = dataset[args.split]
    else:
        dataset = load_dataset(args.dataset, split=args.split, cache_dir=str(args.cache_dir))
    if end >= len(dataset):
        parser.error(f'Task {end} out of range; dataset size is {len(dataset)}')
    failed = False
    for task_id in range(args.task_start, end + 1):
        code = dataset[task_id].get('code')
        if not isinstance(code, str) or not code.strip():
            print(f'Task {task_id}: missing nonempty code field', file=sys.stderr)
            failed = True
            continue
        print(f'Task {task_id}/{end}', flush=True)
        failed = bool(run_task(args, code, key, model, task_id)) or failed
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
