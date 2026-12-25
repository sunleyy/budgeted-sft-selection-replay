"""s1-inspired selection on MATH. Only subject probabilities differ between M2/3/4."""
import random,re
from collections import defaultdict,Counter
from protocol import select,STAGES

MIX=0.75
def reject(row):
    """Observable structural proxies, not a proof of mathematical correctness."""
    sol=row['solution']
    if row['level'] not in {f'Level {i}' for i in range(1,6)}:return 'unknown_level'
    if re.search(r'\[/?asy\]|\\includegraphics|<img\b',row['problem']+'\n'+sol,re.I):return 'figure_markup'
    if sol.count(r'\boxed{')!=1:return 'nonunique_box'
    prefix,tail=sol.split(r'\boxed{')
    if not re.search(r'[a-zA-Z0-9]',prefix):return 'no_work_before_box'
    depth=1
    for i,c in enumerate(tail):
        if c=='{':depth+=1
        elif c=='}':depth-=1
        if depth==0:return None if tail[:i].strip() else 'empty_box'
    return 'open_box'

def outcome(r):
    # Correct takes priority, even if extra tokens subsequently hit the cap.
    if r['correct']:return 'C'
    if r['truncated']:return 'T'
    if not r['parse_valid']:return 'F'
    return 'W'

def counts(records):
    groups=defaultdict(Counter)
    for r in records:groups[r['subject']][outcome(r)]+=1
    assert len(groups)==7 and all(sum(x.values())==10 for x in groups.values())
    return {c:{k:g[k] for k in 'CWTF'} for c,g in sorted(groups.items())}

