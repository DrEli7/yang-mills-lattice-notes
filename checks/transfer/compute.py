"""Run slabs in small independent jobs and save exact coefficient tables."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import defaultdict
from fractions import Fraction as Q
import json
from pathlib import Path
import time
import formal as S
import moments as M
import renewal as R
import support as G

def table(a,m):
    return {str(j):str(x) for j,x in enumerate(a[:m+1]) if x}


def run(n,order,geometry,dual):
    start=time.perf_counter()
    slab=R.Slab(n,order)
    total=defaultdict(Q)
    original=M.path_moment
    count=0
    nonempty=0
    record=[]
    def evaluate(stages,budget,full):
        nonlocal count,nonempty
        v=original(stages,budget,full)
        count+=1
        nonempty+=bool(v)
        if dual:
            from by_edge import edge_moment
            alt=edge_moment(stages,budget,full)
            if dict(alt)!=dict(v):
                raise ArithmeticError((stages,budget,full,v,alt))
        return v
    M.path_moment=evaluate
    try:
        for m,sets in geometry:
            nonzero,raw=slab.collect(m,sets)
            for k,v in raw.items():
                total[k]+=v
            record.append({"s":m,"orbits":len(sets),"kept":nonzero,
                          "raw":{f"{j},{i}":str(v) for (j,i),v in sorted(raw.items()) if v}})
            print("cut",n,"spatial order",m,"shapes",len(sets),
                  "contractions",count,"seconds",round(time.perf_counter()-start,2),flush=True)
    finally:
        M.path_moment=original
    data={}
    for i,mode in enumerate(("A1","E")):
        z=S.times(S.scale(S.times(S.DU,S.DU),4),S.poly([total[j,i] for j in range(order+1)]))
        if n==0:
            z=S.plus(z,S.scale(S.DU,4),S.times(S.scale(S.times(S.DDU,S.U),4),
                     S.poly([total[j,2] for j in range(order+1)])))
        data[mode]=table(z,order)
    for cache in [slab.Z,slab.log,M.path_moment,M.trace_product,M.signature]:
        cache.cache_clear()
    if dual:
        import by_edge as B
        B.edge_moment.cache_clear()
        B.local.cache_clear()
    return {"n":n,"order":order,"checked_by_edge":dual,"calls":count,
            "nonempty":nonempty,"rows":record,"D":data}


def assemble(output,order):
    slabs=[json.loads((output/f"n{i}.json").read_text(encoding="utf8"))
           for i in range(order//2+1)]
    assert all(d["order"]==order and d["n"]==i for i,d in enumerate(slabs))
    result={}
    for k in ("A1","E"):
        vk=[S.poly([Q(row["D"][k].get(str(j),"0")) for j in range(order+1)]) for row in slabs]
        lam,mass=R.mass(vk,order)
        result[k]={"lambda":table(lam,order),"mass":table(mass,order)}
        print(k,"lambda",table(lam,order))
        print(k,"mass",table(mass,order))
    (output/"series.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("paths",sum(d["calls"] for d in slabs),"nonempty",sum(d["nonempty"] for d in slabs))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p=argparse.ArgumentParser()
    p.add_argument("--order",type=int,default=12)
    p.add_argument("--jobs",type=int,default=1)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--dual",action="store_true")
    p.add_argument("--cuts",type=int,nargs="*")
    args=p.parse_args()
    order=args.order
    assert S.N>=order+4 and 2<=order<=16 and order%2==0
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    cuts=args.cuts if args.cuts is not None else list(range(order//2+1))
    assert all(0<=n<=order//2 for n in cuts)
    clock=time.perf_counter()
    geometry=[]
    for m,sets in G.cases(order):
        geometry.append((m,sets))
        print("geometry",m,len(sets),flush=True)
    schedule=sorted(cuts,key=lambda n:abs(n-3))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tasks=[pool.submit(run,n,order,[(m,A) for m,A in geometry if m+2*n<=order+2],args.dual)
               for n in schedule]
        for job in as_completed(tasks):
            x=job.result()
            n=x["n"]
            (output/f"n{n}.json").write_text(json.dumps(x,indent=2)+"\n",encoding="utf8")
            print("saved n",n,x["D"],flush=True)
    if set(cuts)==set(range(order//2+1)):
        assemble(output,order)
    print("elapsed",round(time.perf_counter()-clock,2),flush=True)


if __name__=="__main__":
    main()
