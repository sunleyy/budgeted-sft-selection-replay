import json,zipfile,sys
from pathlib import Path
def verify(path):
    with zipfile.ZipFile(path) as z:
        def get(name):return json.loads(z.read("runs/"+name))
        status=get("status.json")
        assert status["state"]=="COMPLETE" and status["mode"]=="core"
        assert z.testzip() is None
        for f in ("runs/means.csv","runs/contrasts.csv","runs/runs.csv"):assert z.getinfo(f).file_size>0
        arms=["M1","M2","M3","M4","M5","M6","M7","R"]
        assert status["methods"]==arms
        keys={f"{a}_{s}" for s in [42,123] for a in arms}
        assert {p.split("/")[1] for p in z.namelist() if p.endswith("/greedy_done.json")}==keys
        for k in keys:
            assert get(k+"/train.json")["samples"]==490
            assert get(k+"/greedy_done.json")["step"]==65
            for t,n in [("math500",500),("ood",300),("dev72",72)]:
                stats=get(k+"/"+t+"/metrics.json")
                assert stats["questions"]==stats["outputs"]==n
                assert get(k+"/"+t+"/eval_config.json")["n"]==1
        print("VERIFIED 16/16, greedy only, V9_review.zip",flush=True)
if __name__=="__main__":
    if not __debug__:sys.exit(2)
    verify(Path(__file__).parent/"V9_review.zip")
