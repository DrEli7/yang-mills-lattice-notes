"""Coefficient extraction for the internal slab renewal kernel.
All series through excess degree 'order' are over the rationals.
"""
from collections import Counter,defaultdict
from functools import lru_cache
from fractions import Fraction as Q
from itertools import product
from time import perf_counter
from formal import U,ONE,ZERO,N,DU,DDU,scale,times,inverse,log1,poly,plus,power,short
from moments import moment,penalty,eligible,short_budget,path_moment,trace_product,signature
from support import closed,connected,normalize,cases,orbit,required,no_free_side


def add(a,b):
    return tuple(x+y for x,y in zip(a,b))


def combine(out,A,B,mult,budget,full):
    for (p,a,b),s in A.items():
        for (q,c,d),t in B.items():
            ex=add(p,q)
            if full and any(j<6 for j in ex):
                continue
            if not eligible(ex,budget):
                continue
            out[ex,add(a,c),add(b,d)]+=mult*s*t


def cycles(fs):
    # List every subset of the faces with empty mod-two boundary.
    # Form the boundary incidence columns and carry the preimages.
    from support import sides
    rows={}
    basis=[]
    for j,f in enumerate(fs):
        edge=set(sides(f))
        mask=1<<j
        while edge:
            lead=min(edge)
            if lead not in rows:
                rows[lead]=(edge,mask)
                break
            v,p=rows[lead]
            edge.symmetric_difference_update(v)
            mask^=p
        if not edge:
            basis.append(mask)
    values=[0]
    for b in basis:
        values=values+[v^b for v in values]
    return values


@lru_cache(5000)
def subsets(A):
    fs,counts=zip(*sorted(Counter(A).items()))
    parts=[]
    # Euler derivative with respect to the first face.
    for mask in cycles(fs):
        allowed=[range((mask>>i)&1,x+1,2) for i,x in enumerate(counts)]
        for ns in product(*allowed):
            if not ns[0] or ns==counts:
                continue
            B=tuple(f for f,k in zip(fs,ns) for _ in range(k))
            if not connected(B):
                continue
            C=tuple(f for f,m,k in zip(fs,counts,ns) for _ in range(m-k))
            parts.append((normalize(B),normalize(C),Q(ns[0],counts[0])))
    return tuple(parts)


class Slab:
    def __init__(self,n,order,positive=False):
        self.n=n
        self.order=order
        self.positive=positive

    @lru_cache(10000)
    def Z(self,A):
        if not connected(A):
            before=set(A)
            run={before.pop()}
            from support import nbr
            while True:
                ext=before.intersection(set().union(*(nbr(f) for f in run)))
                if not ext:
                    break
                run.update(ext)
                before.difference_update(ext)
            z1=self.Z(normalize(tuple(f for f in A if f in run)))
            if not z1:
                return {}
            z2=self.Z(normalize(tuple(f for f in A if f in before)))
            out=defaultdict(Q)
            combine(out,z1,z2,1,self.order+2-len(A),False)
            return {k:v for k,v in out.items() if v}
        return moment(A,self.n,self.order,self.positive)

    @lru_cache(10000)
    def log(self,A):
        assert connected(A) and closed(A)
        budget=self.order+2-len(A)
        if (self.n==0 and not no_free_side(A)) or required(A)>budget+4*self.n:
            return {}
        out=defaultdict(Q,self.Z(A))
        for B,C,t in subsets(A):
            D=self.log(B)
            if D:
                sign=t if self.positive else -t
                combine(out,D,self.Z(C),sign,budget,short_budget(budget,self.n))
        return {k:v for k,v in out.items() if v}

    def collect(self,sz,sets):
        result=defaultdict(Q)
        count=0
        for A in sets:
            h=self.log(normalize(A))
            if not h:
                continue
            mult=len(orbit(A))
            count+=1
            for (p,a,b),value in h.items():
                if any(j<6 for j in p):
                    continue
                # Cubic average of derivatives in the three normal directions.
                diag=sum(x*y for x,y in zip(a,b))
                tot=sum(a)*sum(b)
                if not self.n:
                    assert sum(a)==sz and a==b
                    tot-=sz
                    diag-=sz
                assert (tot-diag)>=0
                j=sum(p)-4*self.n+sz-2
                assert 0<=j<=self.order
                result[j,0]+=value*mult*Q(tot,3)
                result[j,1]+=value*mult*Q(3*diag-tot,6)
                if not self.n:
                    result[j,2]+=value*mult*Q(sz,3)
        return count,result


def calc(order,verbose=True):
    assert N>=order+4
    table=list(cases(order))
    du2=scale(times(DU,DU),4)
    duu=scale(times(DDU,U),4)
    kernels=[[],[]]
    tic=perf_counter()
    for n in range(order//2+1):
        slab=Slab(n,order)
        total=defaultdict(Q)
        for sz,sets in table:
            if sz+2*n>order+2:
                continue
            cnt,ans=slab.collect(sz,sets)
            for k,v in ans.items():
                total[k]+=v
            if verbose:
                print("n",n,"s",sz,"orbits",len(sets),"nonzero",cnt,
                      "scalar", {j:str(v) for (j,i),v in sorted(ans.items()) if not i and v},
                      "tensor", {j:str(v) for (j,i),v in sorted(ans.items()) if i==1 and v},
                       flush=True)
        for i in range(2):
            z=times(du2,poly([total[j,i] for j in range(order+1)]))
            if n==0:
                z=plus(z,scale(DU,4),times(duu,poly([total[j,2] for j in range(order+1)])))
            kernels[i].append(poly(z[:order+1]))
        if verbose:
            print("slab",n,"D",*(short(v[-1],order) for v in kernels),flush=True)
        slab.Z.cache_clear()
        slab.log.cache_clear()
        path_moment.cache_clear()
        trace_product.cache_clear()
        signature.cache_clear()
    return kernels


def mass(kernel,order):
    # lambda/u^4 = D(1/(lambda/u^4))
    lam=ONE
    for h in range(order//2+2):
        inv=inverse(lam)
        update=plus(*(times(c,power(inv,i)) for i,c in enumerate(kernel)))
        new=poly(update[:order+1])
        if lam==new:
            break
        lam=new
    else:
        raise ArithmeticError("formal iteration did not stabilize")
    return lam,scale(log1(lam),-1)


def main(order):
    if not __debug__:
        raise RuntimeError("Run without optimization")
    start=perf_counter()
    result=[]
    for mode,k in zip(("scalar","tensor"),calc(order)):
        l,m=mass(k,order)
        print(mode,"lambda",short(l,order))
        print(mode,"m+4log(u)",short(m,order))
        result.append(m)
    print("seconds",round(perf_counter()-start,2))
    return result


if __name__=='__main__':
    import sys
    main(int(sys.argv[1]) if len(sys.argv)>1 else 10)
