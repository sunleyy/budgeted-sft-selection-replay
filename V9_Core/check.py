"""CPU checks use frozen split IDs and synthetic probe labels. No reported model scores."""
from policies import *
from protocol import load,ROOT,digest
from sampler import reject
from collections import Counter
def inputs():
    for f,h in read(ROOT/'input_sha256.json').items():
        if not (ROOT/f).exists():raise FileNotFoundError("Frozen inputs absent. See README for restore_inputs.py")
        assert digest(ROOT/f)==h,f
    d=load()
    lookup={r['id']:r for r in d['train']}
    dev={r['id']:r for r in d['dev']}
    pool=read(ROOT/'pool3.json')
    assert len(pool)==len({r['id'] for r in pool})==5804
    assert sum(r['eligible_s1'] for r in pool)==5272
    for r in pool:
        ref=lookup[r['id']]
        assert (ref['type'],ref['level'],reject(ref) is None)==(r['type'],r['level'],r['eligible_s1'])
        assert 0<r['answer_tokens']<r['tokens']<=1024
    panel=[dev[k] for k in read(ROOT/'probe70.json')]
    d['dev72']=[dev[k] for k in read(ROOT/'dev72.json')]
    assert len(panel)==70 and len(d['dev72'])==72 and len({x['id'] for x in panel+d['dev72']})==142
    assert sorted(Counter(x['type'] for x in panel).values())==[10]*7
    assert len(d['internal'])==455
    return lookup,pool,panel,d

def synthetic(panel):
    out=[]
    for t in range(6):
        rec=[]
        for j,x in enumerate(panel):
            i=sorted({r['type'] for r in panel}).index(x['type'])
            rec.append(dict(id=x['id'],subject=x['type'],correct=(j+2*i+t*(i+1))%10<4,
                truncated=(j+t)%17==0,parse_valid=(j+t)%19!=0))
        out.append(dict(samples=98*t,records=rec))
    return out
def test():
    assert __debug__
    _,pool,panel,d=inputs()
    for sd in SEEDS:
        traces=synthetic(panel)
        history={}
        for m in METHODS:
            seq=[]
            for t in range(5):
                part,meta=choose(pool,m,sd,t,traces[:t+1],seq)
                seq+=part
            unique={x['id'] for x in seq}
            assert len(seq)==490 and len(unique)==sum(r['kind']=='new' for r in seq)
            if m=='M6rate':assert all(sum(r['kind']=='replay' for r in seq[j:j+98]) in (10,20,29) for j in [196,294,392])
            else:assert len(unique)==(410 if m in REPLAY else 490)
            if m not in ('M1','L'):assert all(x['eligible_s1'] for x in seq)
            history[m]=seq
        for m,(p,j) in PARENT.items():
            n=(j//13)*98
            assert history[m][:n]==history[p][:n]
        assert all(x['answer_tokens']//32==y['answer_tokens']//32 for x,y in zip(history['L'],history['M2']))
        def only(m,kind):return [x['id'] for x in history[m] if x['kind']==kind]
        assert only('M5','new')==only('M6','new')
        assert only('R','new')==only('M7','new')
        assert only('M5','replay')!=only('M6','replay')
        assert only('M6','new')!=only('M7','new')
        same=[dict(q,records=traces[0]['records']) for q in traces]
        for t in range(1,5):
            args=sd,t,same[:t+1],history['M5'][:98*t]
            assert choose(pool,'M5',*args)[0]==choose(pool,'M6',*args)[0]
    print("PASS: split hashes, no normalized exact overlap, both seeds, 11 policies, fork invariants, no-repeat, matched length, zero-signal equivalence.")
if __name__=='__main__':test()

