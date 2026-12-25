"""Recompute V9 from item decisions and replay the sample selector. No third-party imports."""
import argparse, csv, math, statistics as st, json, sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'V9_Core'))
from protocol import read, SEEDS
from policies import MAIN,choose
from report import interval
E=ROOT/'evidence'
def csvrows(name):
    with (E/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def same(x,y):
    if not (math.isfinite(float(x)) and math.isfinite(float(y))) or abs(float(x)-float(y))>0.000011:
        raise ValueError((x,y))
def main(full=False):
    if not __debug__: raise RuntimeError("Do not disable assertions")
    ids=read(ROOT/'V9_Core/source_index.json')
    targets={'math500':ids['test'],'ood':[a[0] for a in ids['gsm']],'dev72':read(ROOT/'V9_Core/dev72.json')}
    probe_ids=read(ROOT/'V9_Core/probe70.json')
    assert [len(set(x)) for x in targets.values()]==[500,300,72]
    assert len(set(probe_ids))==70 and not set(probe_ids)&set(targets['dev72'])
    assert not set(ids['parts']['train'])&set(ids['parts']['dev'])
    items,sel,probes=defaultdict(list),defaultdict(list),defaultdict(list)
    for x in csvrows('items'):
        items[x['method'],int(x['seed']),x['task']].append(x)
    for x in csvrows('selection'):
        sel[x['method'],int(x['seed'])].append(x)
    for x in csvrows('probes'):
        probes[x['method'],int(x['seed']),int(x['uses'])].append(x)
    pool=read(ROOT/'V9_Core/pool3.json')
    runs={(x['method'],int(x['seed'])):x for x in csvrows('runs')}
    means={x['method']:x for x in csvrows('means')}
    curves={(x['method'],int(x['seed']),int(x['samples'])):x for x in csvrows('curves')}
    assert len(runs)==16 and len(items)==48 and len(probes)==len(curves)==96
    steps=defaultdict(list)
    for x in csvrows('steps'):
        steps[x['method'],int(x['seed'])].append(x)
    assert len(steps)==16
    scores={}
    print('Two-seed means (%) from paired items')
    print('ID   MATH   GSM  Dev72    P@1    P@2    P@3    P@4   prefix512')
    for m in [*MAIN[:6],'R','M7']:
        for s in SEEDS:
            run=runs[m,s]
            opt=steps[m,s]
            assert [int(u['step']) for u in opt]==list(range(1,66))
            assert [int(u['group_size']) for u in opt]==([8]*12+[2])*5
            assert [float(u['lr']) for u in opt]==[1e-5]*52+[5e-6]*13
            for k in ['tokens','supervised']:
                assert sum(int(u[k]) for u in opt)==int(run[k])
            same(math.fsum(float(u['seconds']) for u in opt),run['training_s'])
            same(opt[-1]['budget_seconds'],run['budget_s'])
            for t,expected in targets.items():
                a=items[m,s,t]
                assert [x['id'] for x in a]==expected and all(x['outcome'] in {'C','W','T','F'} for x in a)
                scores[m,s,t]=[int(x['outcome']=='C') for x in a]
                if t=='math500':
                    scores[m,s,'prefix']=[int(x['prefix512_correct']) for x in a]
                    for k in range(1,5):
                        scores[m,s,f'pass{k}']=[1-math.comb(4-int(x['hits4']),k)/math.comb(4,k) for x in a]
            logs=[];history=[]
            for t in range(6):
                n=t*98
                records=probes[m,s,n]
                assert [x['id'] for x in records]==probe_ids
                curve=curves[m,s,n]
                if t:
                    group=opt[(t-1)*13:t*13]
                    assert float(curve['lr'])==float(group[0]['lr'])
                    same(curve['loss'],st.mean(float(u['loss']) for u in group))
                same(curve['accuracy'],100*st.mean(x['outcome']=='C' for x in records))
                for k in ['length','entropy']:same(curve[k],st.mean(float(x[k]) for x in records))
                logs.append(dict(samples=n, records=[dict(id=x['id'],subject=x['subject'],correct=x['outcome']=='C',
                    truncated=x['outcome']=='T',parse_valid=x['outcome'] in ('W','C')) for x in records]))
                if t<5:
                    part,_=choose(pool,m,s,t,logs,history)
                    history+=part
            assert [(x['id'],x['kind']) for x in history]==[(x['id'],x['kind']) for x in sel[m,s]]
            assert len(history)==490 and len(set(x['id'] for x in history))==int(run['distinct'])
            assert sum(x['tokens'] for x in history)==int(run['tokens'])
            assert sum(x['answer_tokens']+1 for x in history)==int(run['supervised'])
            for k in ('math500','ood','dev72','pass1','pass2','pass3','pass4'):
                same(100*st.mean(scores[m,s,k]),run[k])
        vals=[]
        for k in ('math500','ood','dev72','pass1','pass2','pass3','pass4','prefix'):
            byseed=[100*st.mean(scores[m,s,k]) for s in SEEDS]
            if k!='prefix':same(st.mean(byseed),means[m][k])
            if k in ('math500','ood','pass4'):same(st.stdev(byseed),means[m][k+'_seed_sd'])
            vals.append(st.mean(byseed))
        print(f"{m:<3}",' '.join(f'{x:6.2f}' for x in vals))
    for row in csvrows('stage_overlap'):
        a,b=row['contrast'].split('-')
        def pick(m):
            return {x['id'] for x in sel[m,int(row['seed'])] if x['kind']==row['kind'] and x['stage']==row['stage']}
        x,y=pick(a),pick(b)
        assert len(x)==len(y)==int(row['total']) and len(x&y)==int(row['same']) and len(x-y)==int(row['replaced'])
    print('Effects in percentage points. Full mode recomputes interval endpoints.')
    for row in csvrows('contrasts'):
        label,t=row['contrast'],row['metric']
        w={'M7':1,'R':-1,'M6':-1,'M5':1} if label=='interaction' else dict(zip(label.split('-'),[1,-1]))
        ds=[[sum(k*v for k,v in zip(w.values(),q)) for q in zip(*(scores[m,s,t] for m in w))] for s in SEEDS]
        d=[st.mean(i) for i in zip(*ds)]
        for s,x in zip(SEEDS,ds):same(100*st.mean(x),row[f'seed{s}_pp'])
        same(100*st.mean(d),row['mean_pp'])
        if full:
            lo,hi=interval(d,5000)
            same(lo,row['ci_lo']);same(hi,row['ci_hi'])
        if t in ('math500','pass4'):
            print(f"{label:13} {t:8} {100*st.mean(d):+5.2f} [{row['ci_lo']}, {row['ci_hi']}]")
    for sd in SEEDS:
        times=[float(runs[m,sd]['budget_s']) for m in MAIN]
        print('Seed',sd,'min/max budget',round(min(times)/max(times),5))
    for q in csvrows('paired_checks'):
        a,b=q['contrast'].split('-')
        metric=q['metric']
        ds=[]
        for sd in SEEDS:
            x,y=scores[a,sd,metric],scores[b,sd,metric]
            z=[i-j for i,j in zip(x,y)]
            assert (z.count(1),z.count(-1))==(int(q['wins'+str(sd)]),int(q['losses'+str(sd)]))
            ds.append(z)
        d=[st.mean(pair) for pair in zip(*ds)]
        same(100*st.mean(d),q['mean_pp'])
        if full:
            lo,hi=interval(d,5000)
            same(lo,q['ci_lo']);same(hi,q['ci_hi'])
    print('Diagnostics for the report')
    for m in ('M1','M3','M4'):
        hist=Counter(int(x['hits4']) for sd in SEEDS for x in items[m,sd,'math500'])
        gain=sum(sum(scores[m,sd,'math500'])-sum(scores[m,sd,'prefix']) for sd in SEEDS)
        print(m,'hit histogram 0 through 4:',[hist[i] for i in range(5)],'net correct above prefix:',gain)
    details=read(E/'intervention.json')
    for key,expected in details.items():
        pair,sd,kind=key.split('_')
        a,b=pair.split('-')
        x,y=([q['id'] for q in sel[m,int(sd)][196:] if q['kind']==kind] for m in (a,b))
        assert len(x)==len(y)==expected['uses']
        assert sum(i==j for i,j in zip(x,y))==expected['same_position']
        assert sum((Counter(x)&Counter(y)).values())==expected['multiset_overlap']
        assert len(set(x)&set(y))==expected['distinct_overlap']
    for sd in SEEDS:
        reviews=sum(int(q['replaced']) for q in csvrows('stage_overlap') if q['contrast']=='M7-R' and q['kind']=='replay' and int(q['seed'])==sd)
        flips=[sum(x['outcome']=='C' and y['outcome']=='W' for x,y in zip(probes[m,sd,0],probes[m,sd,490])) for m in ('R','M7')]
        print('Seed',sd,'reviews replaced within stage (M7 vs R)',reviews,'final C to W (R, M7)',flips)
    for q in csvrows('levels'):
        a=[x['outcome']=='C' for x in items[q['method'],int(q['seed']),'math500'] if x['level']==q['level']]
        assert len(a)==int(q['n'])
        same(100*st.mean(a),q['accuracy'])
    for m in MAIN:
        for k in ['tokens','supervised','training_s','probe_s','selection_s','budget_s','math500_cut_pct','pass_hours']:
            same(st.mean(float(runs[m,sd][k]) for sd in SEEDS),means[m][k])
        if m!='M1':
            same(float(means[m]['budget_s'])/3600/(float(means[m]['math500'])-float(means['M1']['math500'])),means[m]['gpu_h_per_positive_pp_vs_M1'])
    pilot=read(ROOT/'pilot/summary.json');design=read(ROOT/'pilot/design.json')
    print('Dev overlap',len(set(design['dev_ids'])&set(probe_ids)))
    assert set(design['math_ids'])==set(targets['math500'])
    print('GSM overlap',len(set(design['gsm_ids'])&{int(q.split('/')[-1]) for q in targets['ood']}))
    for name in ('math500','gsm8k300','internal'):
        vals=[100*pilot[m][name]['correct']/pilot[m][name]['total'] for m in 'ABCD']
        a,b,c,d=vals
        same(d-b-c+a,pilot['comparisons_pp'][name]['interaction'])
        print('Pilot',name,'A-D',*(round(x,2) for x in vals),'interaction',round(d-b-c+a,2))
    print('PASS: all 16 final runs, 7,840 training decisions, 96 probes, 13,952 greedy records and 32,000 sampled outcomes (hit counts).')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true',help='Also recompute all paired bootstrap confidence intervals.')
    main(parser.parse_args().full)
