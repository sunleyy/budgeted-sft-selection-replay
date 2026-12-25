"""Same Level-stratified prefix for all runs. No model scores used."""
import random,csv
from collections import defaultdict
from protocol import save,read,SEEDS
def order(rows):
    strata=defaultdict(list)
    for r in rows:strata[str(r['level'])].append(r)
    assert len(rows)==len({x['id'] for x in rows})==500 and len(strata)==5
    quotas={k:150*len(v)//500 for k,v in strata.items()}
    for k in sorted(strata,key=lambda k:(-(150*len(strata[k])%500),k))[:150-sum(quotas.values())]:
        quotas[k]+=1
    rng=random.Random(116)
    chosen=[]
    for k in sorted(strata):
        chosen.extend(rng.sample(sorted(strata[k],key=lambda x:x['id']),quotas[k]))
    rng.shuffle(chosen)
    used={r['id'] for r in chosen}
    assert len(used)==150
    return chosen+[r for r in rows if r['id'] not in used]

def summary(root,methods):
    items=None
    table=[]
    for m in methods:
        for seed in SEEDS:
            path=root/f'{m}_{seed}'/'pass150'
            stats=read(path/'metrics.json')
            ids=read(path/'ids.json')
            if items is None:items=ids
            assert ids==items and len(set(items))==150 and stats['outputs']==600
            table.append([m,seed]+[100*stats[f'pass@{k}'] for k in range(1,5)])
        table.append([m,'mean']+[(a+b)/2 for a,b in zip(table[-2][2:],table[-1][2:])])
    with (root/'pass150.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['method','seed','pass1_pct','pass2_pct','pass3_pct','pass4_pct'])
        w.writerows(table)
    save(root/'pass150_ids.json',items)
