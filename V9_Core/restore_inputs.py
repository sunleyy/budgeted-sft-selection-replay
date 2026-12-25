"""Recreate byte-verified inputs from local exports of the three source datasets."""
import argparse,hashlib,json
from pathlib import Path
from protocol import ROOT,read

def key(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()
def source(path):
    if path.is_dir():
        for f in sorted(path.rglob('*')):
            if f.suffix in ('.json','.jsonl'):yield from source(f)
    elif path.suffix=='.jsonl':
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if line.strip():yield json.loads(line)
    else:
        data=json.loads(path.read_bytes())
        if isinstance(data,list):yield from data
        elif 'train' in data:
            for part in ['train','dev','internal']:yield from data.get(part,[])
        else:yield data

def rebuild(math_train,math500,gsm):
    index=read(ROOT/'source_index.json')
    solutions=read(ROOT/'solution_sha256.json')
    # A repeated prompt may have different worked answers in a source dump.
    by_text={(key(r['problem']),key(r['solution'])):r for r in source(math_train)}
    parts={}
    for name,ids in index['parts'].items():
        parts[name]=[]
        for i in ids:
            h,level,subject=index['math'][i]
            if (h,solutions[i]) not in by_text:
                raise ValueError('Missing frozen MATH problem or reference solution for '+i)
            r=by_text[h,solutions[i]]
            parts[name].append(dict(problem=r['problem'],level=level,type=subject,solution=r['solution'],id=i))
    test={r['unique_id']:r for r in source(math500)}
    lines=[]
    for i in index['test']:
        r=test[i]
        lines.append(json.dumps({k:r[k] for k in ['problem','solution','answer','subject','level','unique_id']})+'\n')
    gsmrows={key(r['problem'] if 'problem' in r else r['question']):r for r in source(gsm)}
    transfer=[]
    for i,h in index['gsm']:
        r=gsmrows[h]
        if 'solution' in r and 'problem' in r:
            q,sol=r['problem'],r['solution']
        else:
            q=r['question']
            sol='\\boxed{'+r['answer'].split('####')[-1].strip().replace(',','')+'}'
        transfer.append(dict(id=i,problem=q,solution=sol,type='GSM8K',level='OOD'))
    blobs={'data/processed/splits.json':json.dumps(parts,indent=2,ensure_ascii=False).replace('\n','\r\n').encode(),
           'data/MATH-500/test.jsonl':''.join(lines).encode(),
           'data/gsm300.json':json.dumps(transfer,ensure_ascii=False).encode()}
    for n,expected in read(ROOT/'input_sha256.json').items():
        if hashlib.sha256(blobs[n]).hexdigest()!=expected:raise ValueError('Dataset or serialization differs: '+n)
    return blobs
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('math_train','math500','gsm'):p.add_argument(k,type=Path)
    args=p.parse_args()
    files=rebuild(**vars(args))
    for f,b in files.items():
        dest=ROOT/f
        if dest.exists() and dest.read_bytes()!=b:raise FileExistsError(f)
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_bytes(b)
    print('Verified all three archived file hashes.')

