"""CPU-only OpenAI-compatible API generation; no compilation, feedback, or automatic retries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request
import urllib.error
from generate_sass import extract_cuda


def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prompts',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--base-url',default='https://api.deepseek.com')
    p.add_argument('--key-env',default='DEEPSEEK_API_KEY')
    p.add_argument('--limit',type=int,default=113,help='Process first N; full task configuration remains frozen for resume')
    p.add_argument('--max-tokens',type=int,default=8192)
    p.add_argument('--timeout',type=int,default=900)
    p.add_argument('--thinking',choices=['disabled','enabled'],default='disabled')
    p.add_argument('--retry-errors',action='store_true',help='Explicitly retry recorded API failures/ambiguous interrupted requests; may incur another charge')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if min(a.limit,a.max_tokens,a.timeout)<=0:p.error('Limits must be positive')
    endpoint=a.base_url.rstrip('/')+'/chat/completions'
    if not endpoint.startswith('https://'):p.error('HTTPS required for API key transmission')
    rows=sorted([json.loads(l) for l in a.prompts.open() if l.strip()],key=lambda r:r['id'])
    ids=[r['id'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate tasks')
    for r in rows:
        if not r['id'].startswith('task_') or not r['id'][5:].isdigit():raise ValueError('Invalid ID')
        if len(r['messages'])!=1 or r['messages'][0]['role']!='user':raise ValueError('Only one answer-free user message allowed')
    config={'provider':'openai-compatible','endpoint':endpoint,'model':a.model,'thinking':a.thinking,
            'temperature':0,'max_new_tokens':a.max_tokens,'ids':ids,
            'dataset_sha256':hashlib.sha256(a.prompts.read_bytes()).hexdigest(),
            'protocol':'one candidate per task, no feedback repair; temperature=0 is not guaranteed deterministic by provider',
            'budget_policy':'fixed provider-token max; not identical to local tokenizer context budget'}
    if a.dry_run:
        print(json.dumps({'tasks':len(rows),'selected':min(a.limit,len(rows)), 'config':config},indent=2));return
    key=os.environ.get(a.key_env)
    if not key:raise ValueError(f'Set {a.key_env}; do not store credentials in scripts/results')
    a.output.mkdir(parents=True,exist_ok=True)
    # Prevent concurrent invocations from making duplicate billable calls.
    import fcntl
    lock=(a.output/'.generation.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cp=a.output/'generation_config.json'
    if cp.exists():
        if json.loads(cp.read_text())!=config:raise ValueError('Configuration changed; use a new output directory')
    elif any(f.name!='.generation.lock' for f in a.output.iterdir()):
        raise ValueError('Output is nonempty without config')
    else:save(cp,config)
    for i,r in enumerate(rows[:a.limit],1):
        task=a.output/r['id'];task.mkdir(exist_ok=True)
        result=task/'result.json';rawpath=task/'api_response.json';startedpath=task/'request_started.json'
        if result.exists():
            old=json.loads(result.read_text())
            if old['status']!='api_error' or not a.retry_errors:
                print(r['id'],'cached',old['status'],flush=True);continue
        if startedpath.exists() and not rawpath.exists() and not a.retry_errors and not result.exists():
            raise ValueError(f"Ambiguous interrupted API call for {r['id']}; inspect before --retry-errors")
        if rawpath.exists():
            response=json.loads(rawpath.read_text());elapsed=None
        else:
            payload={'model':a.model,'messages':r['messages'],'stream':False,'temperature':0,
                     'max_tokens':a.max_tokens,'thinking':{'type':a.thinking}}
            # Record exact answer-free request; no API key is persisted.
            stamp=time.time_ns()
            save(task/f'request_{stamp}.json',payload)
            save(startedpath,{'started_unix':time.time(),'request_file':f'request_{stamp}.json'})
            req=urllib.request.Request(endpoint,data=json.dumps(payload).encode(),headers={
                'Content-Type':'application/json','Authorization':'Bearer '+key})
            begin=time.monotonic()
            try:
                with urllib.request.urlopen(req,timeout=a.timeout) as f: response=json.load(f)
            except (urllib.error.URLError,TimeoutError,OSError,ValueError) as exc:
                save(result,{'id':r['id'],'status':'api_error','format_ok':False,'truncated':False,
                             'error_type':type(exc).__name__,'http_status':getattr(exc,'code',None),
                             'seconds':time.monotonic()-begin,'note':'No automatic retry; not a model compile/verification failure'})
                print(r['id'],'API error; stopped, inspect provider/status before retry',flush=True)
                return
            elapsed=time.monotonic()-begin;save(rawpath,response)
        choices=response.get('choices',[])
        if not choices:raise ValueError(f"No choices: inspect saved api_response.json for {r['id']}")
        c=choices[0];message=c.get('message',{});text=message.get('content') or ''
        if not isinstance(text,str):raise ValueError('Expected text response')
        (task/'response.txt').write_text(text)
        cuda=extract_cuda(text)
        if cuda:
            (task/'custom_ops.cu').write_text(cuda)
            kernels=task/'kernels';kernels.mkdir(exist_ok=True)
            (kernels/'custom_ops.cu').write_text(cuda)
        # Fixed binding is kept in reference_tasks; only generated CUDA belongs here.
        finish=c.get('finish_reason');truncated=finish=='length'
        usage=response.get('usage',{})
        row={'id':r['id'],'status':'truncated' if truncated else 'generated' if cuda and finish=='stop' else 'format_failed',
             'format_ok':cuda is not None and finish=='stop','truncated':truncated,
             'prompt_tokens':usage.get('prompt_tokens'),'generated_tokens':usage.get('completion_tokens'),
             'output_budget':a.max_tokens,'seconds':elapsed,'finish_reason':finish,
             'usage':usage,'response_model':response.get('model'),'response_id':response.get('id'),
             'system_fingerprint':response.get('system_fingerprint')}
        save(result,row);print(f"[{i}/{min(a.limit,len(rows))}] {r['id']} {row['status']}",flush=True)
    completed=[json.loads(p.read_text()) for p in a.output.glob('task_*/result.json')]
    from collections import Counter
    save(a.output/'generation_summary.json',{'expected':len(rows),'recorded':len(completed),'statuses':dict(Counter(r['status'] for r in completed))})


if __name__=='__main__':main()
