"""B6 shared data and sampling protocol. All paths relative to this script."""
from pathlib import Path
from collections import defaultdict,Counter
import random,json,math,hashlib,os,re
ROOT=Path(__file__).resolve().parent
MODEL="Qwen/Qwen3-0.6B"
REV="c1899de289a04d12100db370d81485cdf75e47ca"
SEEDS=(42,123)
STAGES=(98,)*5
LR=1e-5
ACCUM=8
N=sum(STAGES)
BOUNDARIES=tuple(sum(STAGES[:i]) for i in range(len(STAGES)+1))
# Keep the last, smaller accumulation group at each boundary.
GROUPS=tuple((i,min(i+ACCUM,b)) for a,b in zip(BOUNDARIES,BOUNDARIES[1:]) for i in range(a,b,ACCUM))
STEPS=len(GROUPS)
BRANCH_STEP=math.ceil(STAGES[0]/ACCUM)
assert BOUNDARIES==(0,98,196,294,392,490) and STEPS==65 and BRANCH_STEP==13
def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,x):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
    os.replace(tmp,p)
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prompt(tok,row):
    text=row['problem']+"\nSolve briefly. End with exactly one \\boxed{answer}."
    return tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,
                                    add_generation_prompt=True,enable_thinking=False)
def encode(tok,row):
    prefix=tok.encode(prompt(tok,row),add_special_tokens=False)
    answer=tok.encode(row['solution']+tok.eos_token,add_special_tokens=False)
    return prefix+answer,[-100]*len(prefix)+answer
def load():
    d=read(ROOT/'data/processed/splits.json')
    test=[json.loads(x) for x in (ROOT/'data/MATH-500/test.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
    d['math500']=[dict(r,id=r['unique_id'],type=r['subject']) for r in test]
    d['ood']=read(ROOT/'data/gsm300.json')
    keys=['train','dev','internal','math500','ood']
    rows=sum((d[k] for k in keys),[])
    assert [len(d[k]) for k in keys]==[5882,455,455,500,300]
    assert len({r['id'] for r in rows})==len(rows)
    assert len({' '.join(r['problem'].split()) for r in rows})==len(rows),'overlap'
    return d

def select(pool,method,seed,n=N):
    rng=random.Random(seed)
    if method=='M1':
        chosen=rng.sample(pool,n)
    else:raise ValueError(method)
    random.Random(seed+10000).shuffle(chosen)
    assert len(set(r['id'] for r in chosen))==n
    return chosen
