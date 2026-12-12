"""Stream interleaved Slurm console logs; separate final outcomes from warnings."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

HEADER = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \| task=(\d+|None) \|\s*(\w+)\s*\| ([^|]+)\| (.*)')
END = re.compile(r'^任务 (\d+) (成功|失败)(?:：(.*))?$')


def classify(text):
    if text.startswith('Reference preflight failed:'):
        stage = 'reference_preflight'
    elif text.startswith('Initial three-stage generation failed'):
        stage = 'generation'
    elif 'Correctness passed, but profiling failed' in text:
        stage = 'profiling'
    elif text.startswith('Task terminated: environment'):
        stage = 'environment'
    elif text.startswith('Task terminated: resource'):
        stage = 'resource'
    elif 'task-id' in text and 'out of range' in text:
        stage = 'dataset_index'
    else:
        m = re.search(r'Best candidate \d+, stage (\w+):', text)
        stage = m.group(1) if m else 'unknown'
    if 'cudnn development dependency is not linkable' in text:
        kind = 'cudnn_probe_timeout' if 'timed out after 15 seconds' in text else 'cudnn_link_other'
    elif 'CUDA out of memory' in text or 'OutOfMemoryError' in text:
        kind = 'out_of_memory'
    elif 'illegal memory access' in text:
        kind = 'illegal_memory_access'
    elif 'device-side assert' in text:
        kind = 'device_assert'
    elif '"kind": "tensor_values"' in text or 'Tensor-likes are not close' in text or 'Scalars are not close' in text:
        kind = 'numerical_mismatch'
    elif 'CUDART_INF_F' in text and ('undefined' in text or 'not declared' in text):
        kind = 'missing_CUDART_INF_F'
    elif 'state_dict' in text:
        kind = 'state_dict_interface'
    elif 'undefined symbol' in text:
        kind = 'undefined_symbol'
    elif 'Expected all tensors to be on the same device' in text:
        kind = 'cpu_cuda_device_mismatch'
    elif '"kind": "tensor_structure"' in text or '"kind": "output_structure"' in text:
        kind = 'output_structure_mismatch'
    elif 'incompatible function arguments' in text:
        kind = 'binding_argument_mismatch'
    elif 'cublasSgemm failed' in text:
        kind = 'cublas_runtime_failure'
    elif 'out of range' in text and stage == 'dataset_index':
        kind = 'dataset_index_out_of_range'
    elif stage == 'generation':
        kind = 'generation_unspecified'
    else:
        kind = 'unclassified'
    return stage, kind


def scan(path):
    records, started = [], set()
    warnings = Counter()
    warning_tasks = defaultdict(set)
    active = None
    header_note = ''
    lines = 0
    def finish():
        if active is not None:
            active['evidence'] = active.pop('parts').rstrip()
            if active['status'] == 'failed':
                active['stage'], active['error_kind'] = classify(active['evidence'])
            else:
                active.update(stage='success', error_kind='none')
            records.append(active.copy())
    with path.open(errors='replace') as handle:
        for lines, line in enumerate(handle, 1):
            if lines == 1:
                header_note = line.rstrip()
            h = HEADER.match(line)
            if h:
                finish()
                active = None
                timestamp, task, level, logger, message = h.groups()
                if '启动 CUDA Agent' in message and task != 'None':
                    started.add(int(task))
                end = END.match(message)
                if end and task == 'None' and logger.strip() == 'cuda_agent.workflow':
                    task_id, status, reason = end.groups()
                    active = dict(file=path.name, line=lines, timestamp=timestamp,
                                  task_id=int(task_id), status='success' if status == '成功' else 'failed',
                                  parts=(reason or '') + '\n')
                if level == 'WARNING':
                    if message.startswith('API response rejected'):
                        key = 'api_response_rejected'
                    elif '修复 API 连续失败' in message:
                        key = 'repair_api_failure'
                    elif '失败：stage=' in message:
                        match = re.search(r'stage=(\w+)', message)
                        key = 'candidate_failed_' + match.group(1)
                        if 'CUDART_INF_F' in message:
                            key += '_CUDART_INF_F'
                        elif 'illegal memory access' in message:
                            key += '_illegal_memory_access'
                        elif 'not close' in message:
                            key += '_numerical'
                    else:
                        continue
                    warnings[key] += 1
                    if task != 'None':
                        warning_tasks[key].add(int(task))
            elif active is not None and len(active['parts']) < 16000:
                active['parts'] += line[:max(0, 16000-len(active['parts']))]
    finish()
    return records, {'file': path.name, 'bytes': path.stat().st_size, 'lines': lines,
                     'declared_header': header_note, 'started_tasks': len(started),
                     'completed_records': len(records),
                     'actual_task_min': min((r['task_id'] for r in records), default=None),
                     'actual_task_max': max((r['task_id'] for r in records), default=None),
                     'outcomes': dict(Counter(r['status'] for r in records)),
                     'started_without_terminal': sorted(started-{r['task_id'] for r in records}),
                     'warning_events': dict(warnings),
                     'warning_affected_tasks': {k: len(v) for k,v in warning_tasks.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.logs.glob('*.log'))
    if not files:
        parser.error('No .log files')
    all_records, file_reports = [], []
    for path in files:
        records, report = scan(path)
        all_records.extend(records)
        file_reports.append(report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    latest = {}
    for r in sorted(all_records, key=lambda r: (r['timestamp'], r['file'], r['line'])):
        latest[r['task_id']] = r
    failed = [r for r in latest.values() if r['status'] == 'failed']
    summary = {'files': file_reports, 'unique_completed_tasks': len(latest),
               'extra_terminal_records': len(all_records)-len(latest),
               'outcomes': dict(Counter(r['status'] for r in latest.values())),
               'failure_stages': dict(Counter(r['stage'] for r in failed)),
               'failure_kinds': dict(Counter(r['error_kind'] for r in failed)),
               'limitations': ['Only these console logs; not all 6000 tasks.',
                 'Latest observed terminal record per task; not latest report on server.',
                 'Multiline continuation can be interleaved; detailed per-task logs needed to confirm attribution.',
                 'WARNING counts are intermediate events, not final task failures.']}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    with (args.output/'tasks.csv').open('w') as f:
        fields=['task_id','status','stage','error_kind','file','line','timestamp']
        writer=csv.DictWriter(f,fields);writer.writeheader()
        writer.writerows({k:r[k] for k in fields} for r in sorted(latest.values(),key=lambda r:r['task_id']))
    with (args.output/'failure_evidence.jsonl').open('w') as f:
        for r in failed:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='files'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
