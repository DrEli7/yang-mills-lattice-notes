"""Recompute the rational data. Use a fresh local directory for --write.
Example: python -B reproduce.py --case ground --write my-data
Without --write, compare with data/ instead. No network or GPU is used.
"""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
import spin_series as sp
import cubic_series as cub
import last_order as last
import excited
import check_band
import rooted_band as root


def ground():
    big,raw = cub.generate(6,4)
    rows = []
    for k in range(1,7):
        cnt,b,c,p = sp.estimate(big[k])
        rows.append({'order':k,'orbits':cnt,'beta':str(b),'c':str(c),'P':str(p)})
    parts = last.last(7,big,raw)
    return {'merged':rows,'split7':[str(z) for z in parts]}


def response():
    raw = sp.run(4)
    x,k,upper = excited.branch(raw,4,response_at_last=True)
    for i in (2,4):
        assert k[i]==check_band.load(i,Path(__file__).parent/'data')
    return {'atoms':[len(w) for w in x],'upper':list(map(str,upper))}


def smoke():
    l,r = cub.generate(4,4)
    for k in range(2,6):
        a = last.last(k,l,r)
        b = last.direct(k,l,r)
        assert all(abs(u-v)<Q(1,10**20) for u,v in zip(a,b))
    x,k,upper = excited.branch(r)
    for n in (2,4):
        assert root.column(n,False)==root.column(n,True)==k[n]
    small = [Q(7,80),Q(-1259,1024000),Q(2550647,91750400000),
             Q(-93704911,117440512000000)]
    for i,val in enumerate(small):
        fs = (root.ROOT,)*(2*i+4)
        assert root.solve(fs)==root.solve(fs,False)=={root.ROOT:val}
    print("All short coefficient comparisons passed.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--case',choices=('ground','response','smoke'),default='smoke')
    p.add_argument('--write',type=Path)
    a = p.parse_args()
    if a.case=='smoke':
        smoke()
        return
    ref = Path(__file__).parent/'data'
    name = {'ground':'ground.json','response':'X.json'}[a.case]
    result = (ground if a.case=='ground' else response)()
    if a.write:
        a.write.mkdir(exist_ok=True,parents=True)
        (a.write/name).write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
        print('Wrote',a.write/name)
    else:
        assert result==json.loads((ref/name).read_text(encoding='utf8'))
        print('Exact match',name)


if __name__=='__main__':
    main()
