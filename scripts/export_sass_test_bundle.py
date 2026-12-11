"""Export the fixed test tasks, private replay sources, and answer-free API prompts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from prepare_sass_dataset import format_sass


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=Path('data/sass_cuda_refresh_20261125_final/test.jsonl'))
    p.add_argument('--results',type=Path,default=Path('results'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    rows=sorted([json.loads(l) for l in a.dataset.open() if l.strip()],key=lambda r:r['id'])
    ids=[r['id'] for r in rows]
    if len(ids)!=113 or len(set(ids))!=113:
        raise ValueError('Expected exactly 113 unique fixed test tasks')
    prompts=[]
    for r in rows:
        t=r['id']
        if not t.startswith('task_') or not t[5:].isdigit(): raise ValueError(t)
        prompt=r['messages'][0]
        if prompt['role']!='user': raise ValueError(t)
        root=a.results/t
        for name in ['model.py','model_new.py','kernels/custom_ops.cu','kernels/custom_ops_binding.cpp','kernels/custom_ops.sass']:
            if not (root/name).is_file(): raise ValueError(f'Missing {root/name}')
        binding=(root/'kernels/custom_ops_binding.cpp').read_text()
        sass=format_sass((root/'kernels/custom_ops.sass').read_text(),'compact')
        expected=f'固定 binding：\n{binding}\n\nSASS：\n{sass}'
        if not prompt['content'].endswith(expected):
            raise ValueError(f'Current archive differs from frozen prompt: {t}')
        prompts.append({'id':t,'messages':[prompt]})
    a.output.mkdir(parents=True,exist_ok=False)
    hashes={}
    for t in ids:
        src=a.results/t;dst=a.output/'reference_tasks'/t
        dst.mkdir(parents=True)
        # Keep kernels and replay wrappers; torch_compile is outside this experiment.
        shutil.copytree(src/'kernels',dst/'kernels')
        for name in ['model.py','model_new.py','meta.txt','verification.log','profile.log']:
            if (src/name).is_file():shutil.copy2(src/name,dst/name)
        for f in dst.rglob('*'):
            if f.is_file():hashes[str(f.relative_to(a.output))]=hashlib.sha256(f.read_bytes()).hexdigest()
    (a.output/'prompts.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in prompts))
    (a.output/'task_ids.txt').write_text('\n'.join(ids)+'\n')
    manifest={'ids':ids,'source_dataset':str(a.dataset),'dataset_sha256':hashlib.sha256(a.dataset.read_bytes()).hexdigest(),
              'prompts_sha256':hashlib.sha256((a.output/'prompts.jsonl').read_bytes()).hexdigest(),
              'files_sha256':hashes,'protocol':'API receives prompts.jsonl user messages only. reference_tasks contains private reference CUDA; never upload that directory as model input.'}
    (a.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(f'Exported {len(ids)} tasks to {a.output}. API input: prompts.jsonl only.')


if __name__=='__main__':main()
