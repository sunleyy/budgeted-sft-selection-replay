"""Model and evaluator functions extracted verbatim from the V8 archive."""
from engine import *
import re,json

def model_setup(seed,adapter):
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=False
    set_seed(seed)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,padding_side='left')
    tok.padding_side='left'
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,dtype=torch.float16,attn_implementation='sdpa').to('cuda')
    if adapter:
        set_seed(seed)
        model=init_adapter(model)
    return model,tok

def secondary(r):
    text=r['output']
    if r['predicted_answer'] is not None:
        return 'strict',r['correct'],r['predicted_answer']
    # Diagnostic only. Do not count an intermediate answer from an incomplete response.
    if r['truncated']:return 'truncated',False,None
    m=re.search(r'(?:^|\n)\s*(?:\*\*)?final answer\s*:\s*(?:\*\*)?([^\r\n]+)\s*$',text,flags=re.I)
    if not m:return 'missing',False,None
    value=m.group(1).strip().rstrip('.').strip().strip('$').strip()
    if not value or len(value)>120 or '\\boxed' in value:return 'ambiguous',False,None
    ok=score(r'\boxed{'+r['reference_answer']+'}',r'\boxed{'+value+'}')[2]
    return 'explicit_final',ok,value

from sampler import counts
batch_generate=safe_generate

def evaluate3(model,tok,rows,path,n,limit,batch=24,preview=False,restore_ids=None):
    path.mkdir(parents=True,exist_ok=True)
    cache=path.parent/"pass4" if preview else path
    cache.mkdir(exist_ok=True)
    parts=[]
    for i in range(0,len(rows),batch//n):
        dest=cache/f'part_{i:04}.json'
        group=rows[i:i+batch//n]
        repeated=[r for r in group for _ in range(n)]
        if not dest.exists():
            set_seed(91827+i*100)
            reset()
            start=clock()
            res=batch_generate(model,tok,repeated,limit,n>1)
            for j,x in enumerate(res):
                x['draw']=j%n
                x['diagnostic_source'],x['relaxed_correct'],x['relaxed_pred']=secondary(x)
            save(dest,dict(records=res,seconds=clock()-start,peak=peak()))
        q=read(dest)
        assert [x['id'] for x in q['records']]==[r['id'] for r in repeated]
        parts.append(q)
        if len(parts)%4==1:print(path.parent.parent.name,path.name,i+len(group),len(rows),flush=True)
    records=[x for p in parts for x in p['records']]
    if restore_ids is not None:
        rank={v:i for i,v in enumerate(restore_ids)}
        records.sort(key=lambda r:rank[r['id']])
        assert [r['id'] for r in records]==[i for i in restore_ids for _ in range(n)]
    if preview:save(path/'ids.json',[r['id'] for r in rows])
    stats=summarize(records,n)
    assert stats['questions']==len(rows) and stats['outputs']==len(rows)*n
    stats.update(eval_wall_hours=sum(p['seconds'] for p in parts)/3600,peak_gib=max(p['peak'] for p in parts),
                 missing_without_trunc=sum(x['predicted_answer'] is None and not x['truncated'] for x in records),
                 truncated_missing=sum(x['predicted_answer'] is None and x['truncated'] for x in records))
    if n==1:
        stats.update(short32=sum(x['generated_tokens']<=32 for x in records),median_tokens=statistics.median(x['generated_tokens'] for x in records),accuracy_512prefix=statistics.mean(int(x['correct512']) for x in records),
                     missing_512prefix=statistics.mean(int(x['pred512'] is None) for x in records),
                     relaxed_diagnostic=statistics.mean(int(x['relaxed_correct']) for x in records))
    (path/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf8')
    save(path/'metrics.json',stats)
    print(path,stats,flush=True)
    for p in path.glob('part_*.json'):p.unlink()
    return stats
