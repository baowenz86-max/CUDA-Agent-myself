#!/usr/bin/env python3
"""Read-only evaluation analysis. No CUDA, model loading, or evaluation required."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

VERSION = '1.0'


def read(path):
    return json.loads(path.read_text())


def load(root):
    rows = {}
    for path in sorted(root.glob('task_*/result.json')):
        row = read(path)
        task = path.parent.name
        if not re.fullmatch(r'task_\d+', task) or row.get('id', task) != task:
            raise ValueError(f'Invalid task identity: {path}')
        if not isinstance(row.get('status'), str):
            raise ValueError(f'Missing status: {path}')
        rows[task] = row
    if not rows:
        raise ValueError(f'No task_*/result.json found: {root}')
    summary = root / 'summary.json'
    if summary.exists():
        expected = read(summary).get('status_by_task')
        if expected is not None and expected != {t: r['status'] for t, r in rows.items()}:
            raise ValueError(f'Summary/task results disagree: {root}')
    return rows


def evidence(root, task, row):
    # Prefer recorded attempt. Support copying the entire evaluation directory.
    candidates = []
    if row.get('attempt'):
        recorded = Path(row['attempt'])
        candidates += [recorded, root / task / recorded.name]
    candidates.append(root / task)
    return next((p for p in candidates if (p / 'recovered').is_dir()), None)


def classify(root, task, row):
    status = row['status']
    attempt = evidence(root, task, row)
    recovered = row.get('recovered', {})
    phase = 'compile' if status == 'compile_failed' else 'verification'
    log = attempt / 'recovered' / f'{phase}.log' if attempt else None
    content = log.read_text(errors='replace') if log and log.exists() else ''
    report = recovered.get('verification_report') or {}
    report_path = attempt / 'recovered/.correctness/verification.json' if attempt else None
    if not report and report_path and report_path.exists():
        report = read(report_path)
    first = report.get('first_failure') or next(
        (c for c in report.get('checks', []) if c.get('status') == 'failed'), {})
    error = first.get('error') or report.get('error') or {}
    kind = error.get('kind', '') if isinstance(error, dict) else ''
    category = status
    if status in ('compile_failed', 'verification_failed'):
        if recovered.get(phase, {}).get('timeout'):
            category = phase + '_timeout'
        elif status == 'verification_failed' and kind:
            category = 'verification_' + kind
        else:
            patterns = [
                ('environment_ninja', r'ninja.*(required|not found|unavailable)'),
                ('cuda_memory_access', r'illegal memory access|misaligned address|device-side assert'),
                ('out_of_memory', r'out of memory'),
                ('link_or_load', r'undefined symbol|undefined reference|cannot open shared object'),
                ('missing_header', r'No such file or directory|cannot open source file'),
                ('cuda_compile_diagnostic', r'error:|error #\d+'),
                ('runtime_exception', r'RuntimeError|TypeError|ValueError'),
            ]
            category = next((name for name, pat in patterns if re.search(pat, content, re.I)), status + '_unclassified')
    snippets = [line.strip() for line in content.splitlines()
                if re.search(r'error|failed|mismatch|exception|undefined', line, re.I)]
    return dict(category=category, stage=first.get('stage', report.get('stage', '')),
                error_kind=kind, error=json.dumps(error, ensure_ascii=False) if error else '',
                log=str(log) if log and log.exists() else '',
                evidence_missing=bool(status in ('compile_failed', 'verification_failed') and not content and not report),
                excerpt='\n'.join(snippets[:8])[:4000])


def metrics(rows):
    valid = [r for r in rows.values() if r.get('original', {}).get('status') == 'passed'
             and r['status'] != 'infrastructure_error']
    compiled = sum(r.get('recovered', {}).get('compile', {}).get('returncode') == 0 for r in valid)
    passed = sum(r['status'] == 'passed' for r in valid)
    return dict(tasks=len(rows), evaluable=len(valid), compiled=compiled, passed=passed,
                compile_rate=compiled / len(valid) if valid else None,
                pass_rate=passed / len(valid) if valid else None,
                statuses=dict(Counter(r['status'] for r in rows.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path)
    parser.add_argument('--old', type=Path, required=True)
    parser.add_argument('--new', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Must be a new directory')
    parser.add_argument('--version', action='version', version=VERSION)
    args = parser.parse_args()
    roots = {k: v.resolve() for k, v in [('base', args.base), ('old', args.old), ('new', args.new)] if v}
    models = {k: load(v) for k, v in roots.items()}
    ids = set(models['new'])
    if any(set(rows) != ids for rows in models.values()):
        raise ValueError('Task sets differ; refusing a misleading paired comparison')
    details = []
    for task in sorted(ids):
        old, new = models['old'][task], models['new'][task]
        pair_valid = all(r.get('original', {}).get('status') == 'passed'
                         and r['status'] != 'infrastructure_error' for r in (old, new))
        transition = ('new_success' if old['status'] != 'passed' and new['status'] == 'passed'
                      else 'regression' if old['status'] == 'passed' and new['status'] != 'passed'
                      else 'both_passed' if new['status'] == 'passed' else 'both_failed') if pair_valid else 'pair_invalid'
        for name, rows in models.items():
            row = rows[task]
            details.append(dict(id=task, model=name, status=row['status'], transition=transition,
                                **classify(roots[name], task, row)))
    transitions = {label: [d['id'] for d in details if d['model'] == 'new' and d['transition'] == label]
                   for label in ('new_success', 'regression', 'both_passed', 'both_failed', 'pair_invalid')}
    matrix = Counter((models['old'][t]['status'], models['new'][t]['status']) for t in ids)
    summary = dict(version=VERSION, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   sources={k: str(v) for k, v in roots.items()},
                   metrics={k: metrics(v) for k, v in models.items()}, transitions=transitions,
                   transition_matrix=[dict(old=a, new=b, count=n) for (a, b), n in sorted(matrix.items())],
                   new_failure_categories=dict(Counter(d['category'] for d in details if d['model'] == 'new' and d['status'] != 'passed')),
                   evidence_missing=[d['id'] for d in details if d['model'] == 'new' and d['evidence_missing']])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    with (args.output / 'tasks.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    lines = ['# SASS→CUDA 逐任务分析', '', '分类为日志/结构化报告的启发式特征，不代表已确认根因；未运行任何模型或验证。', '',
             '| 模型 | 任务 | 有效评测 | 编译通过 | 功能通过 |', '|---|---:|---:|---:|---:|']
    for name, m in summary['metrics'].items():
        lines.append(f"| {name} | {m['tasks']} | {m['evaluable']} | {m['compiled']} | {m['passed']} |")
    for label, tasks in transitions.items():
        lines += ['', f'## {label} ({len(tasks)})', '', ', '.join(tasks) or '无']
    lines += ['', '## 新版失败特征', '', '```json', json.dumps(summary['new_failure_categories'], ensure_ascii=False, indent=2), '```', '',
              '逐任务证据、旧版与新版错误和日志路径见 tasks.csv。缺失证据见 summary.json 的 evidence_missing；未自动挑选不明确的 attempt。', '',
              '结论范围：给定完整宿主 binding 的自定义 CUDA 恢复；固定测试集上的后续分析。启发式近重复筛查不保证无泄漏，数据与训练步数同时变化，不能作纯数据量因果解释。']
    (args.output / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
