"""Restore the frozen inputs. Network access is only used in online mode."""
import argparse, tempfile, json, sys, os, shutil
from pathlib import Path
from urllib.request import urlopen
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'V9_Core'))
from restore_inputs import rebuild
from protocol import ROOT as CORE, read
from check import inputs
def fetch(repo,rel,dest):
    url=os.environ.get('HF_ENDPOINT','https://huggingface.co').rstrip('/')+'/datasets/'+repo+'/resolve/main/'+rel
    print('Fetching',repo,rel,flush=True)
    if not url.startswith('https://'):raise ValueError('Use an HTTPS data endpoint')
    with urlopen(url,timeout=60) as src, dest.open('wb') as out:
        shutil.copyfileobj(src,out)
def gsm_export(gsm,dest):
    if gsm.suffix=='.parquet':
        import pyarrow.parquet as pq
        rows=pq.read_table(gsm).to_pylist()
        assert len(rows)==1319
        dest.write_text(json.dumps(rows),encoding='utf8')
        return dest
    return gsm
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local',nargs=3,type=Path,metavar=('MATH_TRAIN','MATH_500_JSONL','GSM_TEST'))
    p.add_argument('--pilot',action='store_true',help='Also stage the original GSM8K test parquet for the optional pilot.')
    args=p.parse_args()
    if not __debug__:raise RuntimeError('Do not disable assertions')
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        if args.local:
            tr,te,gsm=args.local
            if tr.is_dir() and list(tr.rglob('train*.parquet')):
                import pyarrow.parquet as pq
                files=sorted(tr.rglob('train*.parquet'))
                tr=d/'train.jsonl'
                with tr.open('w',encoding='utf8') as fp:
                    for src in files:
                        for row in pq.read_table(src).to_pylist():
                            fp.write(json.dumps(row)+'\n')
        else:
            import pyarrow.parquet as pq
            tr,te,gsm=d/'train.jsonl',d/'test.jsonl',d/'gsm.parquet'
            subjects=sorted({k.split('/')[0] for k in read(CORE/'source_index.json')['math']})
            assert len(subjects)==7 and all(s.replace('_','').isalpha() for s in subjects)
            with tr.open('w',encoding='utf8') as fp:
                for sub in subjects:
                    f=d/(sub+'.parquet')
                    fetch('EleutherAI/hendrycks_math',sub+'/train-00000-of-00001.parquet',f)
                    for row in pq.read_table(f).to_pylist():fp.write(json.dumps(row)+'\n')
            fetch('HuggingFaceH4/MATH-500','test.jsonl',te)
            fetch('openai/gsm8k','main/test-00000-of-00001.parquet',gsm)
        data=rebuild(tr,te,gsm_export(gsm,d/'gsm.json'))
        for n,b in data.items():
            path=CORE/n
            if path.exists() and path.read_bytes()!=b:raise FileExistsError(path)
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(b)
        inputs()
        if args.pilot:
            if gsm.suffix!='.parquet':raise ValueError('The pilot needs the full GSM8K test parquet.')
            import hashlib
            rows=json.loads((d/'gsm.json').read_bytes())
            for i,h in read(CORE/'source_index.json')['gsm']:
                assert hashlib.sha256(rows[int(i.split('/')[-1])]['question'].encode()).hexdigest()==h
            path=ROOT/'pilot/test.parquet'
            if path.exists() and path.read_bytes()!=gsm.read_bytes():raise FileExistsError(path)
            if not path.exists():shutil.copyfile(gsm,path)
        print('PASS: all three SHA-256 checks, split IDs, candidate filters and panel sizes.')
if __name__=='__main__':main()
