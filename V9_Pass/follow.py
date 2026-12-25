"""Only evaluate the sixteen completed V9_Core adapters. No train entry point."""
import os,sys,subprocess,time,zipfile,json,shutil
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'V9_Core'))
from protocol import ROOT,SEEDS,REV,read,save,digest
from run import MAIN,OUT,keys,make
from check import inputs
from verify_core import verify
from night import order,summary
jobs=keys(MAIN)
if not __debug__ or len(set(jobs))!=16:raise RuntimeError('Check Python flags and arms')
def state(phase,**kwargs):
    obj=dict(phase=phase,time=time.strftime('%F %T %z'),**kwargs)
    save(D/'status.json',obj)
    print(obj,flush=True)
def done(k,t):return OUT/k/(t+'_done.json')
def plan():
    rows=inputs()[3]['math500']
    q=order(rows)
    assert len(q)==len(set(x['id'] for x in q))==500
    assert [x['id'] for x in rows]==read(ROOT/'source_index.json')['test']
    return q,[x['id'] for x in rows]
def checkenv():
    env=read(OUT/'environment.json')
    for f,h in env['files'].items():assert digest(ROOT/f)==h,f
    import engine as e
    from runtime import model_setup,evaluate3
    from importlib.metadata import version
    for k,v in env['versions'].items():assert version(k)==v,k
    assert str(e.torch.__version__)==env['torch']
    assert e.torch.cuda.device_count()>=1
    assert all(e.torch.cuda.get_device_name(i)==env['gpu'] for i in range(e.torch.cuda.device_count()))
    plan()
    print('PASS: Matching GPU configuration, fixed environment, 16 adapters planned, 150 + 350 unique items per adapter')
def worker(t,arms):
    from runtime import model_setup,evaluate3
    import engine as e
    assert t in ('pass150','pass4')
    q,ids=plan()
    model,tok=model_setup(42,True)
    for k in arms:
        assert k in jobs
        if done(k,t).exists():continue
        folder=OUT/k
        f=folder/'snapshots/step_065.pt'
        assert digest(f)==read(folder/'trained.json')['snapshots']['65']
        e.install(model,e.restore(f))
        short=t=='pass150'
        rows=q[:150] if short else q
        dest=folder/t
        e.lock(dest/'eval_config.json',dict(method=k.split('_')[0],seed=int(k.split('_')[1]),revision=REV,
          step=65,adapter=digest(f),split='math500',n=4,batch=24,max_new_tokens=1024,thinking=False,
          temperature=.7,top_p=.95,top_k=0,order_seed=116,questions=len(rows)))
        if not (dest/'metrics.json').exists():
            if not short:
                assert done(k,'pass150').is_file()
                assert all((dest/f'part_{i:04}.json').exists() for i in range(0,150,6))
            print('Evaluating',k,t,time.ctime(),flush=True)
            evaluate3(model,tok,rows,dest,4,1024,24,preview=short,restore_ids=None if short else ids)
        stats=read(dest/'metrics.json')
        assert stats['outputs']==len(rows)*4 and stats['questions']==len(rows)
        if not short:
            def index(path):
                recs=[json.loads(x) for x in path.read_bytes().splitlines()]
                out={(r['id'],r['draw']):r['output'] for r in recs}
                assert len(out)==len(recs)
                return out
            a=index(folder/'pass150/predictions.jsonl')
            b=index(dest/'predictions.jsonl')
            assert len(a)==600 and len(b)==2000 and all(b[i]==s for i,s in a.items())
        save(done(k,t),dict(step=65,sets=[t]))
        print('DONE',k,t,flush=True)
def schedule(t):
    queue=[k for k in jobs if not done(k,t).exists()]
    state(t,remaining=queue)
    running=[]
    try:
        import torch
        count=torch.cuda.device_count()
        devices=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if os.environ.get('CUDA_VISIBLE_DEVICES') else [str(i) for i in range(count)]
        assert len(devices)==count
        for i in range(count):
            arms=queue[i::count]
            if not arms:continue
            with (D/f'{t}_{i}.log').open('a') as log:
                running.append(subprocess.Popen([sys.executable,'-Bu',str(D/'follow.py'),t,*arms],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i]),stdout=log,stderr=subprocess.STDOUT))
    finally:
        codes=[p.wait() for p in running]
    if any(codes) or not all(done(k,t).is_file() for k in jobs):raise RuntimeError((t,codes))
def pack(label):
    tmp=ROOT/(label+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in OUT.rglob('*'):
            if f.is_file() and not f.name.startswith('part_') and f.suffix in ('.csv','.json','.jsonl','.svg','.log','.txt'):
                z.write(f,'runs/'+f.relative_to(OUT).as_posix())
        for folder in [ROOT,D]:
            for f in folder.iterdir():
                if f.suffix in ('.py','.txt','.md','.json','.diff','.sh','.log'):
                    z.write(f,folder.name+'/'+f.name)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and z.getinfo('runs/pass150.csv').file_size>0
        if label=='V9_with_pass':
            assert sum(n.endswith('/pass4_done.json') for n in z.namelist())==16
            assert b'pass4' in z.read('runs/means.csv').splitlines()[0]
    os.replace(tmp,ROOT/(label+'.zip'))
def main():
    verify(ROOT/'V9_review.zip')
    checkenv()
    schedule('pass150')
    summary(OUT,MAIN)
    state('PASS150_READY')
    if not (ROOT/'V9_pass150.zip').exists():pack('V9_pass150')
    schedule('pass4')
    make(OUT,MAIN)
    state('PASS500_SCORED',outputs=32000)
    pack('V9_with_pass')
    state('VERIFIED',archive='V9_with_pass.zip')
if __name__=='__main__':
    if sys.argv[1:] == ['check']:checkenv()
    elif len(sys.argv)>1:worker(sys.argv[1],sys.argv[2:])
    else:main()
