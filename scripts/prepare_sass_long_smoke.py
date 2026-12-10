"""Export a diagnostic-only long-sample set; never changes formal splits."""
import argparse
import hashlib
import json
from pathlib import Path
from prepare_sass_dataset import format_sass, chat_token_count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('results'))
    p.add_argument('--audit', type=Path, default=Path('data/sass_cuda_refresh_20261125_audit'))
    p.add_argument('--final', type=Path, default=Path('data/sass_cuda_refresh_20261125_final'))
    p.add_argument('--model', type=Path, default=Path('models/Qwen2.5-Coder-7B-Instruct'))
    p.add_argument('--output', type=Path, default=Path('data/sass_long40k_smoke_v1'))
    p.add_argument('--max-tokens', type=int, default=40960)
    a = p.parse_args()
    if a.max_tokens <= 32768:
        p.error('max-tokens must exceed 32768')
    if a.output.exists():
        raise ValueError('Output exists; use a new directory')
    config = json.loads((a.audit/'audit_config.json').read_text())
    if config['sass_format'] != 'compact':
        raise ValueError('Expected compact audit')
    rows = [json.loads(line) for line in (a.audit/'lengths.jsonl').open() if line.strip()]
    by_id = {r['task_id']: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate audit IDs')
    held = set()
    for split in ['valid', 'test']:
        held.update(json.loads(line)['id'] for line in (a.final/f'{split}.jsonl').open() if line.strip())
    # Reserve transitive groups linked by recognized reference/source hashes.
    parent = {t:t for t in by_id}
    def find(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t
    seen = {}
    for r in rows:
        keys = [(k, r.get(k)) for k in ['reference_ast_hash','reference_structure_hash']]
        keys += [(k, r.get('files',{}).get(k,{}).get('sha256')) for k in ['cuda','sass']]
        for k,v in keys:
            if not v:
                continue
            key = (k,v)
            if key in seen:
                parent[find(r['task_id'])] = find(seen[key])
            seen[key] = r['task_id']
    reserved = {find(t) for t in held}
    excluded = {'task_1679','task_2315','task_5746','task_5543','task_5582','task_5525'}
    candidates = [r for r in rows if not r['issues'] and 32768 < r.get('total_tokens',0) <= a.max_tokens
                  and r['task_id'] not in held|excluded and find(r['task_id']) not in reserved]
    candidates.sort(key=lambda r:(-r['total_tokens'],r['task_id']))
    selected = candidates[:8]
    if len(selected) < 4:
        raise ValueError('Need at least four long examples')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.model.resolve(),local_files_only=True)
    exported = []
    for r in selected:
        contents = {}
        for kind, name in [('binding','custom_ops_binding.cpp'),('cuda','custom_ops.cu'),('sass','custom_ops.sass')]:
            raw = (a.results/r['task_id']/'kernels'/name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != r['files'][kind]['sha256']:
                raise ValueError(f"Archive changed: {r['task_id']} {kind}")
            contents[kind] = raw.decode()
        prompt = ('根据以下 SASS 和固定 C++ binding 恢复完整 kernels/custom_ops.cu。\n'
                  '实现 binding 声明的所有 launcher，保持接口不变；不要修改 binding。\n'
                  'CUDA 文件不得依赖 torch/ATen/c10/pybind。只输出 CUDA 源码。\n'
                  f"目标架构：{', '.join(r['architectures'])}\n\n"
                  f"固定 binding：\n{contents['binding']}\n\nSASS：\n{format_sass(contents['sass'],'compact')}")
        messages = [{'role':'user','content':prompt},{'role':'assistant','content':contents['cuda']}]
        length = chat_token_count(tokenizer,messages)
        if length != r['total_tokens'] or not 32768 < length <= a.max_tokens:
            raise ValueError(f"Tokenization differs: {r['task_id']} {length}")
        exported.append({'id':r['task_id'],'messages':messages,'total_tokens':length})
        print(r['task_id'],length,flush=True)
    a.output.mkdir(parents=True)
    (a.output/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in exported))
    # Trainer smoke mode disables evaluation; use a training example for encoding only.
    (a.output/'valid.jsonl').write_text(json.dumps(exported[0],ensure_ascii=False)+'\n')
    summary = {'purpose':'resource smoke only; valid is a train duplicate and is NOT an evaluation set',
               'limit':a.max_tokens,'selected':{r['id']:r['total_tokens'] for r in exported},
               'remaining_candidates_after_heuristic_reservation':len(candidates),
               'limitations':'No exhaustive semantic near-duplicate review. Not a formal training dataset.'}
    (a.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
