"""Independent SU(2) contractions.
Integrate one spatial edge at all times, then contract the remaining
magnetic indices locally. This code does not call the transvectants.
"""
from collections import defaultdict
from functools import cache,lru_cache
from fractions import Fraction as Q
from math import comb,prod,lcm,gcd
from itertools import product
from formal import propagation


@cache
def walks(labels):
    if not labels:
        return ((),)
    n=labels[-1]
    out=[]
    for p in walks(labels[:-1]):
        a=p[-1] if p else 0
        for k in range(abs(a-n),a+n+1,2):
            out.append(p+(k,))
    return tuple(out)


@cache
def weight_vector(ns,path,a):
    """Image of x^a y^(k-a) in a sequentially coupled tensor product."""
    if len(ns)==1:
        assert path==ns
        return (((a,),Q(1)),)
    k=path[-1]
    assert 0<=a<=k
    out=defaultdict(Q)
    if a==k:
        r=path[-2]
        n=ns[-1]
        h=(r+n-k)//2
        # Highest weight polynomial (Xv-Yu)^h X^(r-h) u^(n-h)
        for j in range(h+1):
            for p,c in weight_vector(ns[:-1],path[:-1],r-j):
                out[p+(n-h+j,)]+=(-1)**j*comb(h,j)*c
    else:
        # Apply lowering to the next weight vector, without square roots.
        for p,c in weight_vector(ns,path,a+1):
            for i,r in enumerate(p):
                if r:
                    out[p[:i]+(r-1,)+p[i+1:]]+=c*r/(a+1)
    return tuple(sorted((p,c) for p,c in out.items() if c))


@cache
def singlets(ns):
    ans=[]
    for p in walks(ns):
        if p[-1]:
            continue
        v=weight_vector(ns,p,0)
        L=lcm(*(c.denominator for _,c in v))
        vals=[int(c*L) for _,c in v]
        d=gcd(*vals)
        data=tuple((q,x//d) for (q,c),x in zip(v,vals))
        size=sum(Q(x*x,prod(comb(n,b) for n,b in zip(ns,q))) for q,x in data)
        assert size>0
        ans.append((p,data,size))
    return tuple(ans)


@cache
def edge(ns,times,n):
    if sum(ns)%2 or 2*max(ns)>sum(ns):
        return ()
    idx=tuple(sum(i<=t for i in times) for t in range(n))
    out=[]
    for p,v,norm in singlets(ns):
        powers=tuple(p[i-1] if i else 0 for i in idx)
        out.append((powers,v,1/norm))
    return tuple(out)


@cache
def geometry(f):
    i,j=(p for p,x in enumerate(f) if x%2)
    a=tuple(z//2 for z in f)
    b=tuple(z+(k==i) for k,z in enumerate(a))
    c=tuple(z+(k==j) for k,z in enumerate(b))
    d=tuple(z+(k==j) for k,z in enumerate(a))
    p=a,b,c,d
    return p,tuple(tuple(sorted((p[i],p[(i+1)%4]))) for i in range(4))


@lru_cache(160000)
def local(vectors,cups):
    """Contract one invariant tensor on each incident edge."""
    order=sorted(range(len(vectors)),key=lambda i:len(vectors[i]))
    prior=set()
    checks=[]
    for i in order:
        todo=[]
        for x,j,y,k,n in cups:
            if x==i and y in prior:
                todo.append((j,y,k,n,True))
            elif y==i and x in prior:
                todo.append((k,x,j,n,False))
        checks.append(todo)
        prior.add(i)
    choice=[None]*len(order)

    def visit(l):
        res=Q(0)
        i=order[l]
        for t,a in vectors[i]:
            den=1
            neg=0
            for j,y,k,n,first in checks[l]:
                b=choice[y][k]
                if t[j]+b!=n:
                    break
                neg+=t[j] if first else b
                den*=comb(n,b)
            else:
                choice[i]=t
                mult=Q(-a if neg%2 else a,den)
                res+=mult if l+1==len(order) else mult*visit(l+1)
        return res
    return visit(0)


def locate(stages):
    incidence=defaultdict(list)
    points=defaultdict(list)
    for t,layer in enumerate(stages):
        for f,k in layer:
            vs,es=geometry(f)
            slots=[]
            for e in es:
                slots.append(len(incidence[e]))
                incidence[e].append((t,k))
            for i,v in enumerate(vs):
                points[v].append((es[i-1],slots[i-1],es[i],slots[i],k))
    ids={e:i for i,e in enumerate(incidence)}
    tables=[]
    for items in incidence.values():
        times,ns=zip(*items)
        opts=edge(ns,times,len(stages)-1)
        if not opts:
            return (),()
        tables.append(opts)
    corners=[]
    for links in points.values():
        edges=sorted(set(x for x,_,_,_,_ in links)|set(y for _,_,y,_,_ in links))
        pos={e:i for i,e in enumerate(edges)}
        cups=tuple((pos[x],j,pos[y],k,n) for x,j,y,k,n in links)
        corners.append((tuple(ids[e] for e in edges),cups))
    return tables,corners


@lru_cache(60000)
def edge_moment(stages,budget,full):
    """Complete tensor contraction in the spatial-edge channel."""
    n=len(stages)-1
    tables,corners=locate(stages)
    if not tables:
        return ()
    ans=defaultdict(Q)
    for states in product(*tables):
        powers=tuple(tuple(sorted(x[0][j] for x in states if x[0][j])) for j in range(n))
        if sum(max(2,sum(a)-4) for a in powers)>budget:
            continue
        if full and any(sum(a)<6 for a in powers):
            continue
        w=prod(x[2] for x in states)
        for ids,links in corners:
            c=local(tuple(states[i][1] for i in ids),links)
            if not c:
                break
            w*=c
        else:
            options=[[(p,v) for p,v in propagation(a) if p<=budget+4-2*(n-1)]
                     for a in powers]
            for terms in product(*options):
                q=tuple(s for s,_ in terms)
                if full and any(i<6 for i in q):
                    continue
                if sum(2 if i==0 else 4 if i==4 else i-4 for i in q)<=budget:
                    ans[q]+=w*prod(v for _,v in terms)
    return tuple(sorted((q,d) for q,d in ans.items() if d))


def compare(order):
    import moments
    import renewal
    orig=moments.path_moment
    count=0
    def checked(stages,budget,full):
        nonlocal count
        a=orig(stages,budget,full)
        b=edge_moment(stages,budget,full)
        if dict(a)!=dict(b):
            raise ArithmeticError((stages,budget,full,a,b))
        count+=1
        return b
    moments.path_moment=checked
    try:
        result=renewal.main(order)
    finally:
        moments.path_moment=orig
    print("Independent edge contractions matched",count,"calls")
    return result


if __name__=="__main__":
    import sys
    compare(int(sys.argv[1]) if len(sys.argv)>1 else 10)
