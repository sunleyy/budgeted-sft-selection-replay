"""Offline replay of V9 decisions. Standard library only. No benchmark selection."""
from protocol import ROOT,SEEDS,read,save
from policies import MAIN,METHODS,EXTRA
from collections import Counter,defaultdict
from pathlib import Path
import math,statistics as st,csv,json,random
def write(path,rows):
    if not rows:return
    labels=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,labels)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
def acc(values):return 100*st.mean(values)
def interval(ds,n):
    rng=random.Random(116)
    vals=sorted(100*sum(rng.choices(ds,k=len(ds)))/len(ds) for i in range(n))
    return vals[int(n*.025)],vals[int(n*.975)-1]
def compact(x):return round(x,5) if isinstance(x,float) else x
def line_chart(out,curves):
    colors=['#495366','#BC810A','#2283B9','#5043A9','#BD5E3F','#A74077','#008267','#647636','#54606D','#9C4511','#3E6038']
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="750" viewBox="0 0 1220 750"><rect width="1220" height="750" fill="white"/><g font-family="Arial,sans-serif" fill="#142338">']
    def text(x,y,t,size=15,col='#142338'):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}">{t}</text>')
    text(24,35,'Feedback during fine-tuning  /  means of two seeds',24)
    methods=list(dict.fromkeys(r['method'] for r in curves))
    for j,m in enumerate(methods):text(30+106*j,68,m,19,colors[j])
    for a,(field,title) in enumerate([('accuracy','Dev70 correct (%)'),('entropy','Teacher-forced entropy (nats)'),('length','Generated tokens'),('loss','Mean training loss per stage')]):
        x0,y0=78+600*(a%2),127+(a//2)*316
        text(x0,y0-19,title,18)
        data={(m,i):st.mean(r[field] for r in curves if r['method']==m and r['samples']==i)
              for m in methods for i in range(98 if field=='loss' else 0,491,98)}
        mi,ma=min(data.values()),max(data.values())
        pad=max((ma-mi)*.12,.002)
        mi-=pad
        ma+=pad
        for j in range(5):
            y=y0+j*51
            s.append(f'<path d="M{x0} {y}h478" stroke="#DCE3EA"/>')
            text(x0-64,y+5,f'{ma-(ma-mi)*j/4:.3f}',14)
        for i in range(6):text(x0+95.6*i-8,y0+225,98*i)
        text(x0+152,y0+248,'Training example uses',14)
        for j,m in enumerate(methods):
            coords=[(x0+i*478/490,y0+204*(ma-v)/(ma-mi)) for (mm,i),v in data.items() if mm==m]
            pts=' '.join(f'{x:.1f},{y:.1f}' for x,y in coords)
            dash='stroke-dasharray="6,4"' if j>=7 else ''
            s.append(f'<polyline fill="none" stroke="{colors[j]}" stroke-width="2.2" {dash} points="{pts}"/>')
            for x,y in coords:s.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{colors[j]}"/>')
    s.append('</g></svg>')
    out.write_text(''.join(s),encoding='utf8')
def make(root,methods,nboot=5000):
    root=Path(root)
    ids=read(ROOT/'source_index.json')
    expected={'math500':ids['test'],'ood':[r[0] for r in ids['gsm']],'dev72':read(ROOT/'dev72.json'),'internal':ids['parts']['internal']}
    curves,rows,items,alloc,measures,by_level=[],[],[],[],{},[]
    timing=read(root/'time_plan.json')
    def collect(path,t,n=1):
        records=[json.loads(q) for q in (path/'predictions.jsonl').read_bytes().splitlines()]
        assert [r['id'] for r in records]==[i for i in expected[t] for j in range(n)]
        assert [r['draw'] for r in records]==list(range(n))*len(expected[t])
        return records
    for m in methods:
        for sd in SEEDS:
            k=f'{m}_{sd}'
            folder=root/k
            settings=read(folder/'train.json')
            p=read(folder/'monitor.json')
            steps=read(folder/'steps.json')
            for j,q in enumerate(p):
                segment=[r for r in steps if r['stage']==j]
                curves.append(dict(method=m,seed=sd,samples=q['samples'],accuracy=100*q['dev_accuracy'],length=q['length'],entropy=q['entropy'],
                    loss=st.mean(z['loss'] for z in segment) if segment else None,lr=segment[0]['lr'] if segment else None))
            sel=read(folder/'selection.json')
            for i,x in enumerate(sel):alloc.append(dict(method=m,seed=sd,position=i+1,stage=i//98+1,**x))
            row=dict(method=m,seed=sd,uses=len(sel),distinct=len(set(x['id'] for x in sel)),reviews=sum(x['kind']=='replay' for x in sel),
                 steps=settings['steps'],tokens=settings['tokens'],supervised=settings['supervised_tokens'],
                 training_s=settings['train_seconds'],selection_s=settings['selection_seconds'],probe_s=settings['monitor_seconds']-p[-1]['seconds'],
                 budget_s=settings['budget_seconds'],last_probe_s=p[-1]['seconds'],peak_GiB=settings['peak_gib'])
            for t in ('math500','ood','dev72','internal'):
                if t=='internal' and not (folder/'internal_done.json').exists():continue
                rr=collect(folder/t,t)
                measures[m,sd,t]=[int(r['correct']) for r in rr]
                row[t]=acc(measures[m,sd,t])
                metrics=read(folder/t/'metrics.json')
                assert abs(row[t]-100*metrics['accuracy'])<1e-6
                row[t+'_hours']=metrics['eval_wall_hours']
                row[t+'_cut_pct']=acc(int(x['truncated']) for x in rr)
                row[t+'_tokens']=st.mean(x['generated_tokens'] for x in rr)
                if t=='math500':
                    for l in range(1,6):
                        g=[q for q in rr if str(q['level']).split()[-1]==str(l)]
                        by_level.append(dict(method=m,seed=sd,level=l,n=len(g),accuracy=acc(int(q['correct']) for q in g)))
                for r in rr:
                    items.append(dict(method=m,seed=sd,task=t,id=r['id'],subject=r['subject'],level=r['level'],correct=int(r['correct']),
                         outcome=r['outcome'],length=r['generated_tokens'],cut=int(r['truncated'])))
            if (folder/'pass4_done.json').exists():
                rr=collect(folder/'pass4','math500',4)
                hits=[sum(int(x['correct']) for x in rr[i:i+4]) for i in range(0,len(rr),4)]
                meta=read(folder/'pass4/metrics.json')
                for j in range(1,5):
                    field=f'pass{j}'
                    data=[1-math.comb(4-h,j)/math.comb(4,j) for h in hits]
                    row[field]=acc(data)
                    assert abs(row[field]-100*meta[f'pass@{j}'])<1e-6
                    measures[m,sd,field]=data
                row['pass_hours']=meta['eval_wall_hours']
                for item,h in zip([i for i in items if i['method']==m and i['seed']==sd and i['task']=='math500'],hits):item['hits4']=h
            plan=timing[str(sd)]
            if plan['valid'] and k in plan['steps']:
                i=plan['steps'][k]
                row['time_step']=i
                row['time_s']=steps[i-1]['budget_seconds']
                row['time_uses']=steps[i-1]['samples']
                if i==65:row['time_math']=row['math500']
                elif (folder/'timed_done.json').exists():row['time_math']=acc(int(x['correct']) for x in collect(folder/f'timed_{i}','math500'))
            rows.append(row)
    means=[]
    for m in methods:
        subset=[r for r in rows if r['method']==m]
        common=set.intersection(*(set(z) for z in subset))
        x=dict(method=m)
        for field in subset[0]:
            if field in ('method','seed') or field not in common:continue
            vals=[r[field] for r in subset]
            x[field]=max(vals) if field=='peak_GiB' else st.mean(vals)
            if field in ('math500','ood','pass4','internal'):x[field+'_seed_sd']=st.stdev(vals)
        gain=x['math500']-means[0]['math500'] if means else 0
        x['vs_M1_pp']=gain
        x['gpu_h_per_positive_pp_vs_M1']=x['budget_s']/3600/gain if gain>1e-8 else 'NA'
        means.append(x)
    effects=[]
    contrasts=[('M2','M1'),('M3','M2'),('M4','M3'),('M5','M3'),('M6','M5'),('M7','M6'),('M7','R'),('R','M5'),
               ('M7','M5'),('M7','M4'),('M7','M1'),('L','M1'),('M2','L'),('J','M6'),('M7','J'),('M6rate','M5')]
    contrasts=[(a+'-'+b,{a:1,b:-1}) for a,b in contrasts]+[('interaction',{'M7':1,'R':-1,'M6':-1,'M5':1})]
    for label,weights in contrasts:
        for target in ['math500','ood','pass1','pass2','pass3','pass4','internal']:
            if not all((m,s,target) in measures for m in weights for s in SEEDS):continue
            diff=[[sum(z*v for z,v in zip(weights.values(),item)) for item in zip(*(measures[m,s,target] for m in weights))] for s in SEEDS]
            d=[(x+y)/2 for x,y in zip(*diff)]
            lo,hi=interval(d,nboot)
            ratios=[]
            training_ratios=[]
            for sd in SEEDS:
                cost=[r['budget_s'] for r in rows if r['method'] in weights and r['seed']==sd]
                ratios.append(min(cost)/max(cost))
                net=[r['training_s'] for r in rows if r['method'] in weights and r['seed']==sd]
                training_ratios.append(min(net)/max(net))
            effects.append(dict(contrast=label,metric=target,seed42_pp=acc(diff[0]),seed123_pp=acc(diff[1]),mean_pp=acc(d),
                ci_lo=lo,ci_hi=hi,paired_items=len(d),conditional_bootstrap=nboot,min_training_only_ratio=min(training_ratios),min_time_ratio=min(ratios),within_5pct=min(ratios)>=.95))
    for name,data in [('runs',rows),('means',means),('contrasts',effects),('curves',curves),('decisions',items),
                      ('selection',alloc),('levels',by_level)]:
        write(root/(name+'.csv'),[{k:(v if k=="lr" else compact(v)) for k,v in r.items()} for r in data])
    line_chart(root/'curves.svg',curves)
    print('Means (%). Dashes indicate pending or unrequested metrics.')
    for x in means:print(x['method'],*[f"{t}={x[t]:.2f}" if t in x else t+'=--' for t in ('math500','ood','pass1','pass4')])
if __name__=='__main__':
    import sys
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'runs'
    ready=[m for m in METHODS if all((folder/f'{m}_{s}/greedy_done.json').exists() for s in SEEDS)]
    assert set(MAIN)<=set(ready)
    make(folder,ready)

