"""One stage of the experiment on one visible GPU."""
import os,sys,shutil,hashlib
from protocol import ROOT,read,save,digest,MODEL,REV,SEEDS
from check import inputs
from policies import CFG,METHODS,PARENT,REPLAY
from runtime import model_setup,evaluate3
import engine as e
import torch
OUT=ROOT/'runs'
def signature(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def fit(method,seed,folder,model,tok,data):
    lookup,pool,panel,d=data
    init=signature(e.get_peft_model_state_dict(model))
    cfg=dict(method=method,seed=seed,initial=init,source=None)
    if method in PARENT:
        parent,step=PARENT[method]
        src=folder.parent/f'{parent}_{seed}'
        assert read(src/'config.json')['initial']==init
        checkpoint=src/f'branch_{step}.pt'
        assert digest(checkpoint)==read(src/'trained.json')['branches'][str(step)]
        cfg.update(source=dict(parent=parent,step=step,hash=digest(checkpoint)))
        if not (folder/'resume.pt').exists():
            state=e.restore(checkpoint)
            assert len(state['log'])==step and len(state['chosen'])==98*(step//13) and len(state['probes'])==1+step//13
            assert state['chosen']==read(src/'selection.json')[:len(state['chosen'])]
            tmp=folder/'inherit.tmp'
            shutil.copyfile(checkpoint,tmp)
            assert digest(tmp)==digest(checkpoint)
            os.replace(tmp,folder/'resume.pt')
    e.lock(folder/'config.json',cfg)
    if not (folder/'train.json').exists():
        e.train(model,tok,lookup,pool,panel,folder,35,1024,method,seed)
    sel=read(folder/'selection.json')
    cost=read(folder/'train.json')
    assert len(sel)==490 and cost['steps']==65 and sum(r['tokens'] for r in sel)==cost['tokens']
    assert len({r['id'] for r in sel})==sum(r['kind']=='new' for r in sel)
    if method!='M6rate':assert len({r['id'] for r in sel})==(410 if method in REPLAY else 490)
    paths={str(i):digest(folder/'snapshots'/f'step_{i:03}.pt') for i in range(53,66)}
    branches={str(i):digest(folder/f'branch_{i}.pt') for i in (13,26)} if method in ('M3','M5') else {}
    save(folder/'trained.json',dict(snapshots=paths,branches=branches))
    print('TRAINED',method,seed,cost,flush=True)
def job(task,key):
    method,sd=key.split('_')
    seed=int(sd)
    assert method in METHODS and seed in SEEDS
    folder=OUT/key
    folder.mkdir(exist_ok=True,parents=True)
    data=inputs()
    model,tok=model_setup(seed,True)
    if task=='train':return fit(method,seed,folder,model,tok,data)
    step=65
    assert task=='greedy'
    weight=folder/'snapshots'/f'step_{step:03}.pt'
    assert digest(weight)==read(folder/'trained.json')['snapshots'][str(step)]
    e.install(model,e.restore(weight))
    d=data[3]
    targets=['math500','ood','dev72']
    for t in targets:
        dest=folder/t
        dest.mkdir(exist_ok=True)
        e.lock(dest/'eval_config.json',dict(method=method,seed=seed,revision=REV,split=t,step=step,
            adapter=digest(weight),n=1,batch=24,max_new_tokens=1024,thinking=False,temperature=None,top_p=None,top_k=None))
        if not (dest/'metrics.json').exists():evaluate3(model,tok,d[t],dest,1,1024,24)
        assert read(dest/'metrics.json')['outputs']==len(d[t])
    save(folder/'greedy_done.json',{'step':step,'sets':targets})
if __name__=='__main__':
    if not __debug__ or not torch.cuda.is_available():raise RuntimeError('Expected a CUDA GPU and Python without -O')
    job(*sys.argv[1:])

