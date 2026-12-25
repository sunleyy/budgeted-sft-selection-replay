"""Verify decisions, timing and shared states before any evaluation."""
from policies import *
from protocol import load,digest,save
from check import inputs
from collections import defaultdict
OUT=ROOT/'runs'
def keys(methods):
    return [f'{m}_{s}' for m in methods for s in SEEDS]
def timing(times):
    close=lambda x:min(x)>=max(x)*CFG['time_min_ratio']
    finals=[row[-1]['budget_seconds'] for row in times.values()]
    if close(finals):
        return dict(valid=True,full=True,ratio=min(finals)/max(finals),steps={k:65 for k in times})
    cap=min(finals)
    choices={k:[r for r in v if r['step']>=53 and r['budget_seconds']<=cap] for k,v in times.items()}
    if all(choices.values()):
        selected=[v[-1]['budget_seconds'] for v in choices.values()]
        if close(selected):
            return dict(valid=True,full=False,ratio=min(selected)/max(selected),cap=cap,
                        steps={k:v[-1]['step'] for k,v in choices.items()})
    return dict(valid=False,full=False,ratio=min(finals)/max(finals),steps={})
def verify(methods,root=OUT):
    _,pool,probe,d=inputs()
    plans={}
    probes={}
    diag={}
    for sd in SEEDS:
        times={}
        inits=set()
        seqs={}
        for m in methods:
            k=f'{m}_{sd}'
            path=root/k
            config=read(path/'config.json')
            assert config['method']==m and config['seed']==sd
            inits.add(config['initial'])
            info=read(path/'trained.json')
            assert info['snapshots']['65']==digest(path/'snapshots/step_065.pt')
            tr=read(path/'train.json')
            times[k]=read(path/'steps.json')
            assert [z['samples'] for z in times[k]]==[t*98+j for t in range(5) for j in (*range(8,97,8),98)]
            assert [s['lr'] for s in times[k]]==[lr for lr in CFG['stage_lr'] for _ in range(13)]
            p=read(path/'monitor.json')
            assert len(p)==6 and all([x['id'] for x in q['records']]==[x['id'] for x in probe] for q in p)
            assert abs(tr['budget_seconds']-tr['train_seconds']-tr['selection_seconds']-sum(x['seconds'] for x in p[:-1]))<.01
            probes[k]=p
            seq=[]
            logs=read(path/'policy.json')
            assert len(logs)==5
            for t in range(5):
                rows,meta=choose(pool,m,sd,t,p[:t+1],seq)
                assert dict(stage=t+1,**meta)==logs[t],(k,t,'feedback')
                seq.extend(rows)
            assert seq==read(path/'selection.json')
            assert sum(r['answer_tokens']+1 for r in seq)==tr['supervised_tokens']
            seqs[m]=seq
            if m in PARENT:
                a,j=PARENT[m]
                source=config['source']
                f=root/f'{a}_{sd}'/f'branch_{j}.pt'
                assert source==dict(parent=a,step=j,hash=digest(f))
                n=j//13
                assert seq[:98*n]==read(f.parent/'selection.json')[:98*n]
                assert p[:n+1]==read(f.parent/'monitor.json')[:n+1]
                assert times[k][:j]==read(f.parent/'steps.json')[:j]
        assert len(inits)==1
        if 'M6' in seqs:
            assert [i for i in seqs['M6'] if i['kind']=='new']==[i for i in seqs['M5'] if i['kind']=='new']
        if 'L' in seqs:
            assert [r['answer_tokens']//32 for r in seqs['M2']]==[r['answer_tokens']//32 for r in seqs['L']]
        if 'M7' in seqs:
            assert all([r['kind'] for r in seqs[m]]==[r['kind'] for r in seqs['M5']] for m in (set(methods)&REPLAY)-{'M6rate'})
        plans[str(sd)]=timing({k:v for k,v in times.items() if k.split('_')[0] in MAIN})
        for a,b in [('M4','M3'),('M6','M5'),('M7','M6'),('M7','R'),('M7','J'),('R','M5'),('M2','L')]:
            if not {a,b}<=set(methods):continue
            def ids(m,kind):
                return [r['id'] for r in seqs[m][196:] if r['kind']==kind]
            for kind in ('new','replay'):
                x,y=ids(a,kind),ids(b,kind)
                if not x:continue
                diag[f'{a}-{b}_{sd}_{kind}']=dict(uses=len(x),same_position=sum(u==v for u,v in zip(x,y)),
                      multiset_overlap=sum((Counter(x)&Counter(y)).values()),distinct_overlap=len(set(x)&set(y)))
    save(root/'time_plan.json',plans)
    save(root/'intervention.json',diag)
    print('Validated every selection, prefix, timing and replay boundary',plans,flush=True)
    return plans
if __name__=='__main__':verify(MAIN+[m for m in EXTRA+['M6rate'] if all((OUT/f'{m}_{s}/trained.json').exists() for s in SEEDS)])

