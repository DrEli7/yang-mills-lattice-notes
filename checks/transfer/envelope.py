"""Unsigned moment bounds for dispersion, before angular cancellation."""
from fractions import Fraction as Q
from collections import defaultdict
from pathlib import Path
import json
import time
import argparse
import support as G
import moments as M
import renewal as R
import formal as S


def envelopes(order):
    data={}
    geo=list(G.cases(order))
    for n in range(order//2+1):
        slab=R.Slab(n,order,positive=True)
        upper=defaultdict(Q)
        for s,shapes in geo:
            if s+2*n>order+2:
                break
            for A in shapes:
                vals=slab.log(G.normalize(A))
                if not vals:
                    continue
                mult=len(G.orbit(A))
                for (p,a,b),v in vals.items():
                    if any(e<6 for e in p):
                        continue
                    t=sum(a)*sum(b)-(s if not n else 0)
                    j=sum(p)-4*n+s-2
                    assert 0<=j<=order and t>=0 and v>=0
                    upper[j,0]+=mult*abs(v)*Q(t,3)
                    upper[j,1]+=mult*abs(v)*Q(t,3)*(s-1)**2
                    if not n:
                        upper[j,2]+=mult*abs(v)*Q(s,3)
            print("envelope cut",n,"order",s,"elapsed",round(time.perf_counter()-start,1),flush=True)
        data[str(n)]={f"{j},{r}":str(v) for (j,r),v in sorted(upper.items()) if v}
        for f in [slab.Z,slab.log,M.path_moment,M.trace_product,M.signature]:
            f.cache_clear()
    return data


def totals(data,order):
    y=[list(x) for x in [S.ZERO,S.ZERO]]
    a=S.scale(S.times(S.DU,S.DU),4)
    b=S.scale(S.times(S.DDU,S.U),4)
    for n,raw in data.items():
        p=Q(3,2)**int(n)
        for key,v in raw.items():
            j,r=map(int,key.split(','))
            v=p*Q(v)
            row=b if r==2 else a
            for k in range(order+1-j):
                y[r%2][j+k]+=abs(row[k])*v
    return y


def show(data,order):
    A,B=totals(data,order)
    print("order, unweighted, second moment")
    for j in range(0,order+1,2):
        print(j,A[j],B[j],float(A[j]),float(B[j]))
    for u in (Q(1,1000),Q(1,2000),Q(1,5000)):
        print(u,*(float(sum(row[j]*u**(j-4) for j in range(6,order+1))) for row in (A,B)))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p=argparse.ArgumentParser()
    p.add_argument("--order",type=int,default=14)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    assert 4<=args.order<=16 and not args.order%2
    start=time.perf_counter()
    data=envelopes(args.order)
    args.output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    show(data,args.order)
