"""Compute and audit rational columns. The worker option uses local CPU only."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter
import json
import random
from concurrent.futures import ProcessPoolExecutor
import rooted_band as rb


def calc(job):
    fs,syms,trim = job
    coeffs = rb.solve(fs,trim)
    return syms,coeffs


def aggregate(n,workers=1,trim=True,checkpoint=None):
    size,cls = rb.representatives(n)
    assert (size,len(cls))=={2:(13,3),4:(185,25),6:(2727,237),8:(40902,2996)}[n]
    start = perf_counter()
    print('basis',n,size,len(cls),
          Counter(sum(i%2 for i in Counter(fs).values()) for fs,ss in cls),flush=True)
    jobs = [(fs,syms,trim) for fs,syms in cls]
    random.Random(3107).shuffle(jobs)
    out = defaultdict(Q)
    pool = None
    if workers>1:
        pool = ProcessPoolExecutor(max_workers=workers)
        it = pool.map(calc,jobs,chunksize=2)
    else:
        it = map(calc,jobs)
    try:
        for j,(syms,coeffs) in enumerate(it,1):
            for s in syms:
                for p,v in coeffs.items():
                    out[rb.transform(p,s)] += v
            if j%max(1,len(jobs)//12)==0:
                msg = f'order {n}  {j}/{len(jobs)}   {perf_counter()-start:.1f} s'
                if checkpoint:
                    Path(checkpoint).write_text(msg+'\n',encoding='utf8')
                print(msg,flush=True)
    finally:
        if pool:
            pool.shutdown()
    out = {g:v for g,v in out.items() if v}
    print('result',n,len(out),'sum',sum(out.values()),'abs sum',sum(map(abs,out.values())),
          round(perf_counter()-start,2),flush=True)
    check_column(n,out)
    return out


def check_column(n,data):
    assert n in (2,4,6,8)
    assert len(data)=={2:13,4:63,6:173,8:367}[n]
    area = {rb.ROOT}
    for _ in range(n//2):
        area |= set().union(*(rb.neighbors(f) for f in area))
    assert set(data)<=area
    if n==2:
        assert data[rb.ROOT]==Q(-11,560)
        assert all(data[q]==Q(-1,112) for q in rb.neighbors(rb.ROOT))
    for g,v in data.items():
        assert v
        for s in range(len(rb.GROUP)):
            assert data[rb.transform(g,s)]==v
    expected = {
        2:Q(-71,560),
        4:Q(-12097402853,150678528000),
        6:Q(8657612911787552929031,624211859740832563200000),
        8:Q(1334658045893453869685002504729959245150050772953363,
             260833109516268293695452048701643846122156851200000000),
    }
    assert sum(data.values())==expected[n]


def store(n,out,dirname):
    path = Path(dirname)
    path.mkdir(exist_ok=True,parents=True)
    obj = {'n':n,'row':str(sum(out.values())),'abs':str(sum(map(abs,out.values()))),
           'column':[[*f,str(v)] for f,v in sorted(out.items())]}
    file = path/f'K{n}.json'
    file.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
    assert load(n,path)==out


def load(n,dirname):
    obj = json.loads((Path(dirname)/f'K{n}.json').read_text(encoding='utf8'))
    assert all(len(row)==6 and all(type(w) is int for w in row[:5])
               and tuple(row[3:5]) in rb.AXES for row in obj['column'])
    data = {tuple(row[:5]):Q(row[5]) for row in obj['column']}
    assert len(data)==len(obj['column']) and n==obj['n']
    assert sum(data.values())==Q(obj['row'])
    assert sum(map(abs,data.values()))==Q(obj['abs'])
    check_column(n,data)
    return data


def main():
    op = argparse.ArgumentParser()
    op.add_argument('--order',type=int,default=6,choices=(2,4,6,8))
    op.add_argument('--workers',type=int,default=1,choices=range(1,9))
    op.add_argument('--output')
    op.add_argument('--compare',action='store_true',
                    help='compare every regenerated entry to data/ before optional output')
    op.add_argument('--status')
    op.add_argument('--untrimmed',action='store_true')
    args = op.parse_args()
    out = aggregate(args.order,args.workers,not args.untrimmed,args.status)
    if args.compare:
        assert out==load(args.order,Path(__file__).resolve().parent/'data')
        print(f'Exact match K{args.order}.json')
    if args.output:
        store(args.order,out,args.output)


if __name__=='__main__':
    main()
