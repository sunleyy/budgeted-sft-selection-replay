"""Single-host launcher. A worker owns one GPU, stages are resumable."""
import os,sys,time,zipfile,subprocess,traceback,argparse
from pathlib import Path
from protocol import ROOT,save,read,digest,MODEL,REV,SEEDS
from policies import MAIN,EXTRA,METHODS,PARENT,CFG
from audit import OUT,verify,keys
from importlib.metadata import version
from report import make
def status(stage,**info):
    obj=dict(state=stage,time=time.strftime('%F %T %z'),**info)
    save(OUT/'status.json',obj)
    print(obj,flush=True)
def pack():
    tmp=ROOT/'reviews.tmp'
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(OUT.rglob('*')):
            if not f.is_file() or f.name.startswith('part_') or f.suffix not in ('.csv','.json','.jsonl','.svg','.log','.txt'):continue
            z.write(f,'runs/'+f.relative_to(OUT).as_posix())
        for f in ROOT.iterdir():
            if f.suffix in ('.py','.txt','.md','.json','.diff','.sh') and f.name!='initialize.py':
                z.write(f,'code/'+f.name)
    os.replace(tmp,ROOT/'V9_review.zip')
def devices():
    import torch
    ns=torch.cuda.device_count()
    labels=[torch.cuda.get_device_name(i) for i in range(ns)]
    ids=os.getenv('CUDA_VISIBLE_DEVICES','')
    ids=ids.split(',') if ids.strip() else list(map(str,range(ns)))
    if len(set(labels))!=1 or len(ids)!=ns:raise ValueError('Expose one or more identical GPUs.')
    env={'gpu':labels[0],'torch':str(torch.__version__),'cuda':torch.version.cuda,'python':sys.version.split()[0],
         'versions':{p:version(p) for p in ['peft','transformers','accelerate','tokenizers','math-verify','huggingface-hub','numpy']},
         'files':{f.name:digest(f) for f in ROOT.iterdir() if f.suffix in ['.py','.json','.sh'] and f.name!='initialize.py'}}
    import engine
    engine.lock(OUT/'environment.json',env)
    print('GPUs',labels,env['torch'],flush=True)
    from huggingface_hub import snapshot_download
    args=dict(revision=REV,allow_patterns=['*.safetensors','*.json','*.txt','*.jinja'],max_workers=3)
    try:
        p=Path(snapshot_download(MODEL,local_files_only=True,**args))
        if not list(p.glob('*.safetensors')) or not (p/'tokenizer.json').exists():raise FileNotFoundError
    except Exception:
        snapshot_download(MODEL,**args)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    from transformers import AutoTokenizer
    from protocol import encode
    from check import inputs
    lookup,pool,panel,d=inputs()
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,padding_side='left',local_files_only=True)
    for row in pool:
        x,y=encode(tok,lookup[row['id']])
        if len(x)!=row['tokens'] or len(x)-y.count(-100)!=row['answer_tokens']+1:raise ValueError('Different tokenizer or row '+row['id'])
    print('Full tokenizer audit OK',flush=True)
    return ids

def marker(t,k):
    return OUT/k/('trained.json' if t=='train' else t+'_done.json')
def schedule(task,jobs,gpus):
    queue=[j for j in jobs if not marker(task,j).exists()]
    running={}
    while queue or running:
        for gpu in list(running):
            proc,name,handle=running[gpu]
            if proc.poll() is None:continue
            handle.close()
            del running[gpu]
            if proc.returncode or not marker(task,name).exists():
                failure=(OUT/f'{task}_{name}.log').read_text(encoding='utf8',errors='replace')[-2400:]
                for p,n,h in running.values():p.wait();h.close()
                raise RuntimeError(f'Failed {task} {name}\n'+failure)
            print('DONE',task,name,flush=True)
        for gpu in gpus:
            if gpu in running:continue
            for job in queue:
                m,sd=job.split('_')
                if task=='train' and m in PARENT and not marker('train',PARENT[m][0]+'_'+sd).exists():continue
                log=open(OUT/f'{task}_{job}.log','a',encoding='utf8')
                proc=subprocess.Popen([sys.executable,'-Bu','worker.py',task,job],cwd=ROOT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)
                running[gpu]=(proc,job,log)
                queue.remove(job)
                status(task,active={g:v[1] for g,v in running.items()},queued=queue)
                break
        if queue and not running:raise RuntimeError('Unresolved dependency '+str(queue))
        if running:time.sleep(2)

def main():
    OUT.mkdir(exist_ok=True)
    status('preflight',mode='core')
    g=devices()
    if not g: raise RuntimeError('At least one CUDA GPU is required')
    groups=['M3','M5','M1','M2','M4','M6','M7','R']
    assert set(groups)==set(MAIN) and len(groups)==len(MAIN)==8
    assert len(set(keys(groups)))==len(keys(groups))==16
    schedule('train',keys(groups),g)
    plans=verify(MAIN)
    schedule('greedy',keys(MAIN),g)
    make(OUT,MAIN)
    status('COMPLETE',mode='core',methods=MAIN,matched={s:p['valid'] for s,p in plans.items()})
    pack()
    print('COMPLETE: V9_review.zip')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('No -O')
    if sys.argv[1:] not in ([],['core']):raise SystemExit('Only core supported')
    try:main()
    except Exception as ex:
        traceback.print_exc()
        status('FAILED',error=str(ex)[-900:])
        raise
