"""V9. All decisions depend only on pool metadata and Dev70 probe outcomes."""
from collections import Counter,defaultdict
import random
from protocol import ROOT,STAGES,SEEDS,LR,ACCUM,read,select,MODEL,REV
from sampler import outcome,counts
CFG=read(ROOT/'config.json')
assert CFG['stage_lr']==[1e-5]*4+[5e-6] and CFG['forget_shrinkage']==4 and CFG['review_mix_cap']==.75
MAIN=CFG['methods']
EXTRA=CFG['extras']
RATE='M6rate'
METHODS=MAIN+EXTRA+[RATE]
REPLAY={'M5','M6','M7','R','J',RATE}
TARGET={'M6','M7','J'}
PERSIST={'R','M7'}
DYNAMIC={'M4','J'}|PERSIST
# Shared full training state, not just the same seed or ordered IDs.
PARENT={'M4':('M3',26),'M5':('M3',13),**{k:('M5',26) for k in REPLAY-{'M5'}}}
assert MAIN==['M1','M2','M3','M4','M5','M6','M7','R'] and EXTRA==['L','J']
assert tuple(CFG['stages'])==STAGES and CFG['replay_slots']==[0,20,20,20,20]
assert tuple(CFG['seeds'])==SEEDS and CFG['update_after']==[196,392]
assert (CFG['model'],CFG['revision'],CFG['lr'],CFG['accumulation'])==(MODEL,REV,LR,ACCUM)
assert [CFG[k] for k in 'microbatch optimizer clip weight_decay lora_r lora_alpha dropout targets thinking dtype max_train max_new_tokens monitor_batch eval_batch pass_n temperature top_p top_k uniform time_min_ratio'.split()]==[1,'AdamW',1,.01,8,16,0,['q_proj','v_proj'],False,'float16',1024,1024,35,24,4,.7,.95,0,.25,.95]

def signals(first,now):
    a={r['id']:r for r in first}
    assert len(a)==70 and a.keys()=={r['id'] for r in now}
    d=counts(now)
    for v in d.values():v.update(U=0,F=0,recovered=0)
    for r in now:
        start=a[r['id']]
        assert start['subject']==r['subject']
        t=outcome(start)+outcome(r)
        v=d[r['subject']]
        if t=='WW':v['U']+=1
        if t=='CW':v['F']+=1
        if t=='WC':v['recovered']+=1
    return d

def weights(method,t,probes):
    idx=t-t%2 if method in DYNAMIC else 0
    stats=signals(probes[0]['records'],probes[idx]['records'])
    # At initialization every selected error is persistent by construction.
    key='U' if method in PERSIST and idx>0 else 'W'
    scores={k:(v[key]+1)**2*(v['C']+1) for k,v in stats.items()}
    w={k:1/7 if method=='M2' else .25/7+.75*s/sum(scores.values()) for k,s in scores.items()}
    assert abs(sum(w.values())-1)<1e-9
    return w,dict(probe=None if method=='M2' else 98*idx,rule='uniform' if method=='M2' else key,
                  probabilities=w,counts=stats)

def curated(pool,used,w,seed,t,size):
    cells=defaultdict(list)
    for x in pool:
        if x['eligible_s1'] and x['id'] not in used:
            cells[x['type'],int(x['level'][-1])].append(x)
    for (c,l),g in cells.items():
        random.Random(f'{seed}/{t}/{c}/{l}').shuffle(g)
        g.sort(key=lambda x:-x['rank_tokens'])
    rng=random.Random(seed+10000+t)
    out=[]
    for j in range(size):
        keys=[c for c in sorted(w) if any(cells[c,l] for l in range(1,6))]
        assert len(keys)==7
        c=rng.choices(keys,weights=[w[k] for k in keys],k=1)[0]
        levels=[l for l in range(1,6) if cells[c,l]]
        l=rng.choices(levels,weights=[(l+3)*len(cells[c,l]) for l in levels],k=1)[0]
        items=cells[c,l]
        rr=random.Random(seed*1000000+t*10000+j)
        while True:
            pos=0
            while rr.getrandbits(1):pos+=1
            if pos<len(items):break
        out.append(items.pop(pos))
    return out

def length_control(pool,seed,probes):
    target=[]
    uniform,_=weights('M2',0,probes)
    for t,n in enumerate(STAGES):
        target+=curated(pool,{x['id'] for x in target},uniform,seed,t,n)
    cells=defaultdict(list)
    for x in pool:cells[x['answer_tokens']//32].append(x)
    rng=random.Random(seed)
    for g in cells.values():rng.shuffle(g)
    return [cells[r['answer_tokens']//32].pop() for r in target]

def review(history,signals_now,active,n,seed,t):
    # Fixed random keys couple controls. Unit weights give uniform sampling
    # over unique historical items. A zero signal reproduces the same draw.
    import math
    rng=random.Random(f'{seed}/review/{t}')
    size=Counter(r['type'] for r in history)
    total=len(history)
    fsum=sum(signals_now[c]['F'] for c in size)
    weights={c:1.0 for c in size}
    if active and fsum:
        # Shrink sparse 10-question signals towards uniform replay over items.
        mix=CFG['review_mix_cap']*fsum/(fsum+CFG['forget_shrinkage'])
        for c,m in size.items():
            weights[c]=1-mix+mix*total*signals_now[c]['F']/(m*fsum)
    keys=[(-math.log(1-rng.random())/weights[row['type']],row['id'],row) for row in history]
    return [r[2] for r in sorted(keys)[:n]],weights

def choose(pool,method,seed,t,probes,previous):
    assert method in METHODS and seed in SEEDS and len(probes)==t+1 and len(previous)==98*t
    assert [p['samples'] for p in probes]==[98*i for i in range(t+1)]
    history=[{k:v for k,v in x.items() if k!='kind'} for x in previous if x['kind']=='new']
    used={x['id'] for x in history}
    assert len(history)==len(used)
    n=CFG['replay_slots'][t] if method in REPLAY else 0
    stat=signals(probes[0]['records'],probes[t]['records'])
    # Optional historical rate ablation on the unified mixed-subject stream.
    # The common stage-2 checkpoint replaces the subject-specific anchor.
    rate_drop=None
    if method==RATE and t>=2:
        anchor=counts(probes[2]['records'])
        rate_drop=sum(max(0,anchor[c]['C']-v['C']) for c,v in stat.items())/70
        n=round(98*(.1 if rate_drop==0 else .2 if rate_drop<.10 else .3))
    if method in ('M1','L'):
        seq=select(pool,'M1',seed) if method=='M1' else length_control(pool,seed,probes)
        assert history==seq[:98*t]
        fresh,meta=seq[98*t:98*(t+1)],dict(probe=None,rule=method,probabilities={})
    else:
        w,meta=weights(method,t,probes)
        fresh=curated(pool,used,w,seed,t,98-n)
    prior,review_w=review(history,stat,method in TARGET and t>=2,n,seed,t) if n else ([],{})
    # Scatter reviews at the same positions in each arm. New examples stay ordered.
    slots=set(random.Random(f'{seed}/mix/{t}').sample(range(98),n))
    a,b=iter(fresh),iter(prior)
    part=[dict(next(b),kind='replay') if j in slots else dict(next(a),kind='new') for j in range(98)]
    assert len(part)==len(set(r['id'] for r in part))==98
    assert all((r['id'] in used)==(r['kind']=='replay') for r in part)
    if rate_drop is not None:meta['mean_drop']=rate_drop
    return part,dict(**meta,now=stat,review_weights=review_w,review_source=98*t if n and t>=2 and method in TARGET else None,
        new_by_subject=dict(Counter(r['type'] for r in fresh)),replay_by_subject=dict(Counter(r['type'] for r in prior)))

