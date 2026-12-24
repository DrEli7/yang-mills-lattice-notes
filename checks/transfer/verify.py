"""Cross-check series and face sets using separate recurrences.
Run without -O. Does not import the main geometry until comparison.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product,permutations
from pathlib import Path
from math import factorial
from time import perf_counter
import argparse
import json


def bessel(order):
    """Riccati and differential recurrences, without composing any I series."""
    import formal as S
    m=S.N+3
    b=[Q(0)]*(m+1)
    b[1]=Q(4)
    for n in range(2,m+1):
        # ((1-u^2)b-3u)b'=b
        known=sum((b[i]-(b[i-2] if i>=2 else 0)-3*(i==1))*
                  (n-i+1)*b[n-i+1] for i in range(1,n+1))
        b[n]=-known/(n+3)
    assert list(S.BETA)==b[:S.N+1]
    # b' * v = 1 and b' * w = v'
    v=[Q(0)]*(m)
    w=[Q(0)]*(m-1)
    for j in range(m):
        v[j]=(int(j==0)-sum((i+1)*b[i+1]*v[j-i] for i in range(1,j+1)))/b[1]
    for j in range(m-1):
        w[j]=((j+1)*v[j+1]-sum((i+1)*b[i+1]*w[j-i] for i in range(1,j+1)))/b[1]
    assert list(S.DU[:order+1])==v[:order+1]
    assert list(S.DDU[:order+1])==w[:order+1]
    prior=[Q(1)]+[Q(0)]*S.N
    for k in range(1,S.N+1):
        r=[Q(0)]*(S.N+1)
        for n in range(1,S.N+1):
            # b*r' = b'*(b*prior - (k+2+u*b)*r)
            rhs=sum(i*b[i]*(sum(b[j]*(prior[n-i+1-j]-
                    (r[n-i-j] if j<=n-i else 0)) for j in range(1,n-i+2))-
                    (k+2)*r[n-i+1]) for i in range(1,n+1))
            lhs=sum(b[i]*(n-i+1)*r[n-i+1] for i in range(2,n+1))
            r[n]=(rhs-lhs)/(b[1]*(k+n+2))
        assert tuple(r)==S.S[k],(k,r,S.S[k])
        prior=r
    print("Riccati, two derivatives and all Bessel ratios verified",S.N,flush=True)


# Independent coordinates (normal, lower corner). Edges (direction, lower corner).
@cache
def moved(p,i,step):
    a=list(p)
    a[i]+=step
    return tuple(a)


@cache
def border(f):
    d,*a=f
    p=tuple(a)
    b,c=[i for i in range(3) if i!=d]
    return frozenset(((b,*p),(c,*p),(b,*moved(p,c,1)),(c,*moved(p,b,1))))


@cache
def incident(e):
    d,*a=e
    p=tuple(a)
    return frozenset((3-d-b,*moved(p,b,j)) for b in range(3) if b!=d for j in (-1,0))


@cache
def around(f):
    return frozenset().union(*(incident(e) for e in border(f)))


@cache
def footprint(f):
    d,x,y,z=f
    return (d,y,z) if not d else (d,x,z) if d==1 else (d,x,y)


def fixed(A):
    _,x,y,z=map(min,zip(*A))
    return tuple(sorted((d,a-x,b-y,c-z) for d,a,b,c in A))


def surfaces(N):
    """Search all irreducible closed sets. Always resolve one odd edge.
    Additional reducible solutions are harmless. There is no volume bound.
    """
    found=defaultdict(set)
    visits=0
    origin=(0,0,0)
    def extend(A,edge,proj):
        nonlocal visits
        visits+=1
        if not edge:
            found[len(A)].add(fixed(A))
            return
        left=N-len(A)
        if len(edge)>4*left or len(proj)>left:
            return
        options=incident(min(edge))-A
        for f in options:
            extend(A|{f},edge^border(f),proj^{footprint(f)})
    for d in range(3):
        f=(d,*origin)
        extend(frozenset({f}),border(f),{footprint(f)})
    print("odd edge recursion",visits,"nodes",
          {k:len(v) for k,v in sorted(found.items())},flush=True)
    return found

PERMS=tuple((p,s) for p in permutations(range(3)) for s in product((-1,1),repeat=3))


@cache
def reoriented(f):
    d,*a=f
    return tuple((p.index(d),*(a[j] if t==1 else -a[j]-int(j!=d)
                 for j,t in zip(p,s))) for p,s in PERMS)


def variants(A):
    return {fixed(z) for z in zip(*(reoriented(f) for f in A))}


def on_edge(tiles):
    """Translate each surface to every one of its edges."""
    at=defaultdict(set)
    for T in tiles:
        for e in set().union(*(border(f) for f in T)):
            axis,x,y,z=e
            at[axis].add(tuple((d,a-x,b-y,c-z) for d,a,b,c in T))
    return at


def attach(A,at):
    seen=set()
    for axis,x,y,z in set().union(*(border(f) for f in A)):
        for T in at[axis]:
            extra=tuple((d,a+x,b+y,c+z) for d,a,b,c in T)
            if extra not in seen:
                seen.add(extra)
                yield extra


def generate(order):
    N=order+2
    pieces=surfaces(N)
    pieces[2]={((i,0,0,0),)*2 for i in range(3)}
    situated={j:on_edge(t) for j,t in pieces.items()}
    prior={}
    for m in range(2,N+1,2):
        candidates=set(pieces.get(m,()))
        cap=3*(N-m)
        for j in sorted(pieces):
            if j>=m:
                break
            for A in prior[m-j]:
                unique=set(A)
                edges=Counter(e for f in unique for e in border(f))
                leaves={e for e,h in edges.items() if h==1}
                old={e for f,k in Counter(A).items() if k==2 for e in border(f) if e in leaves}
                def include(B):
                    if m==N:
                        new=set(B)-unique
                        add=Counter(e for f in new for e in border(f))
                        return (not leaves.difference(add)
                                and all(h!=1 or e in edges for e,h in add.items()))
                    if j==2:
                        b=border(B[0])
                        return len(old-b)+len(b-edges.keys())<=cap
                    active=set().union(*(border(f) for f in B))
                    # Existing exposed doubled faces lose the touched edges.
                    # A surface adds distinct faces with >=2 faces per side.
                    return len(old-active)<=cap
                if j==2:
                    options=((f,f) for f in set().union(*(around(g) for g in unique)))
                else:
                    options=attach(A,situated[j])
                for B in options:
                    if include(B):
                        candidates.add(fixed(A+B))
        prior[m]=[]
        ans={}
        while candidates:
            A=candidates.pop()
            cycle=variants(A)
            candidates.difference_update(cycle)
            representative=min(cycle)
            assert representative not in ans
            ans[representative]=len(cycle)
            prior[m].append(representative)
        yield m,ans


def translate(A):
    def convert(p):
        n,=tuple(i for i,x in enumerate(p) if x%2==0)
        return (n,*(x//2 for x in p))
    return tuple(sorted(map(convert,A)))


def geometry(order,out=None):
    import support as G
    summary={}
    stream=generate(order)
    for m,classes in G.cases(order):
        n,ind=next(stream)
        assert n==m
        size=sum(ind.values())
        for A in classes:
            alt=variants(translate(A))
            assert ind.pop(min(alt))==len(alt)==len(G.orbit(A))
        assert not ind,(m,min(ind))
        print("exact orbit check",m,len(classes),size,flush=True)
        summary[str(m)]=[len(classes),size]
    if out:
        out.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    return summary

def collision():
    """Keep every endpoint position in a case where grouping too early fails."""
    from fractions import Fraction as Q
    from math import prod
    import moments as M
    import renewal as R
    import support as G
    shape=((0,1,1),(0,1,1),(0,1,3),(1,0,3),(1,1,2),(1,1,4),(1,2,3),(2,1,3))
    n=2
    order=14
    endpoint=((6,8),(1,0,1),(2,0,0))
    fs=tuple(sorted(set(shape)))
    def plus(x,y):
        return tuple(a+b for a,b in zip(x,y))
    def ok(q):
        return all(a<=b for a,b in zip(q,endpoint[0]))
    @cache
    def values(A):
        out=defaultdict(Q)
        count=Counter(A)
        for v in product(*(M.choices(n,count[f],False) for f in fs)):
            seq=tuple(tuple((f,s[0][t]) for f,s in zip(fs,v) if s[0][t]) for t in range(n+1))
            left=tuple(s[2] for s in v)
            right=tuple(s[3] for s in v)
            if sum(left)>2 or sum(right)>2:
                continue
            for q,c in M.path_moment(seq,24,False):
                if ok(q):
                    out[q,left,right]+=c*prod(s[1] for s in v)
        return {j:v for j,v in out.items() if v}
    @cache
    def logarithm(A):
        out=defaultdict(Q,values(A))
        x=Counter(A)
        for part in product(*(range(x[f]+1) for f in fs)):
            B=tuple(f for f,k in zip(fs,part) for _ in range(k))
            if not B or B==A or not G.closed(B) or not G.connected(B):
                continue
            C=tuple(f for f,k in zip(fs,part) for _ in range(x[f]-k))
            for (q,a,b),v in logarithm(B).items():
                for (r,c,d),w in values(C).items():
                    if ok(plus(q,r)):
                        out[plus(q,r),plus(a,c),plus(b,d)]-=Q(len(B),len(A))*v*w
        return {j:v for j,v in out.items() if v}
    def project(a):
        return tuple(sum(v for f,v in zip(fs,a) if G.normal(f)==i) for i in range(3))
    vals=sorted(v for (q,a,b),v in logarithm(shape).items()
                if (q,project(a),project(b))==endpoint)
    exact=R.Slab(n,order).log(shape)[endpoint]
    bound=R.Slab(n,order,positive=True).log(shape)[endpoint]
    assert vals==[-8,-8,4,4] and sum(vals)==exact==-8
    assert abs(exact)<sum(map(abs,vals))==24<=bound==120
    print("displacement regression",list(map(str,vals)),str(exact),str(bound),flush=True)


def exp_bounds(x):
    t=Q(1)
    total=t
    for j in range(1,31):
        t*=x/j
        total+=t
    return total,total+(t*x/31)/(1-x/32)


def upper(x):
    return exp_bounds(x)[1]


def constants():
    x=Q(9,16)
    d=upper(x)-1
    c=(d-x)/4
    N=d/3
    w=x/3+(d-x)/2
    assert (1-c)/(1-c-N)<exp_bounds(Q(308,1000))[0]
    assert (Q(1,3)+d/2)/(1-w)<Q(993,1000)
    rt=Q(26,100)
    rs=Q(139,10000)
    b=Q(558,10000)
    assert Q(308,1000)*(3*rt)**4<Q(1141,10000)
    assert Q(1141,10000)+8*b<x
    for r,B in [(rt,Q(115,100)),(rs,b)]:
        assert 4*r+r*B**2/6*upper(B*B/16)/(2-upper(B*B/12))<B
        assert 2-upper(B*B/8)>0
        assert B**2/24*upper(B*B/16)/(2-upper(B*B/8))<rt
    u=Q(1,1000)
    assert b*u/rs<Q("0.004015")
    assert 18*(upper(4*Q("0.004015"))-1)<Q("0.292")
    assert Q(3,2)*(rs/rt**3)**2<=1
    X=u/rs
    Y2=1/(30000*rt**6)
    assert 1/(30000*u*u)>Q(3,2)
    assert 2*u**2+8/b*5*X**4<Q("0.020")
    assert 2*u**2+8/b*max(5*X**4,3*X**2*Y2)<Q("0.242")
    assert 8/b*17*X**16/u**4<Q("0.001256")
    assert 4/b*17**3*X**16/u**4<Q("0.181358")
    assert Q("0.000644")+Q("0.001256")<Q("0.002")
    assert Q("0.004523")+Q("0.181358")<Q("0.186")
    assert Q("3.6")/Q(22,7)**2-Q("0.186")>Q("0.17")
    rad=Q(1,125)
    assert 8/b*19*(rad/rs)**18<Q("0.131")
    assert exp_bounds(Q("0.142"))[0]>1/Q("0.868")
    assert Q("0.142")*(u/rad)**18/(1-(u/rad)**2)<Q("8.1e-18")
    print("analytic constants verified",flush=True)


def check_envelope(path):
    import envelope as E
    data=json.loads(path.read_text(encoding="utf8"))
    assert sorted(map(int,data))==list(range(8))
    assert all(Q(v)>=0 for raw in data.values() for v in raw.values())
    A,B=E.totals(data,14)
    u=Q(1,1000)
    R=sum(A[j]*u**(j-4) for j in range(6,15))
    W=sum(B[j]*u**(j-4) for j in range(6,15))/2
    assert R<Q("0.000644") and W<Q("0.004523")
    print("positive tables checked",float(R),float(W),flush=True)
    return A,B

def times(x,y):
    H=len(x)-1
    return [sum(x[i]*y[j-i] for i in range(j+1)) for j in range(H+1)]


def ratio_series(v):
    """Construct the entire open-end covariance, then take successive ratios."""
    H=len(v[0])-1
    cov=[v[0]]
    for m in range(1,H+4):
        c=v[m][:] if m<len(v) else [Q(0)]*(H+1)
        for n in range(min(m,len(v))):
            c=list(map(sum,zip(c,times(v[n],cov[m-1-n]))))
        cov.append(c)
    def divide(a,b):
        assert b[0]==1
        y=[]
        for i in range(H+1):
            y.append(a[i]-sum(b[j]*y[i-j] for j in range(1,i+1)))
        return y
    lam=divide(cov[-1],cov[-2])
    assert lam==divide(cov[-2],cov[-3])==divide(cov[-3],cov[-4])
    d=divide([-k*r for k,r in enumerate(lam)],lam)
    log=[Q(0)]+[a/i for i,a in enumerate(d) if i]
    return lam,log


def unpack(v,H):
    return [Q(v.get(str(i),'0')) for i in range(H+1)]


def data(root,order,dual=True):
    """Check unsummed spatial rows, analytic radius and renewal solution."""
    import formal as S
    V={k:[] for k in ("A1","E")}
    counts=[0,0]
    for n in range(order//2+1):
        d=json.loads((root/f"n{n}.json").read_text(encoding="utf8"))
        assert d["n"]==n and d["order"]==order
        if dual:
            assert d["checked_by_edge"] is True
        counts[0]+=d["calls"]
        counts[1]+=d["nonempty"]
        z=[[Q(0)]*(order+1) for _ in range(3)]
        assert [row["s"] for row in d["rows"]]==list(range(2,order+3-2*n,2))
        for row in d["rows"]:
            assert 0<=row["kept"]<=row["orbits"]
            for key,x in row["raw"].items():
                j,k=map(int,key.split(','))
                assert row['s']-2+2*n<=j<=order and j%2==0
                assert k in (0,1) or (k==2 and not n)
                z[k][j]+=Q(x)
        a=S.DU[:order+1]
        b=S.DDU[:order+1]
        for i,k in enumerate(V):
            v=unpack(d["D"][k],order)
            expected=[4*x for x in times(a,times(a,z[i]))]
            if n==0:
                shift=[Q(0)]+times(b,z[2])[:-1]
                expected=[r+4*(x+y) for r,x,y in zip(expected,a,shift)]
            assert v==expected and all(not v[j] for j in range(1,order+1,2))
            assert all(not v[j] for j in range(min(2*n+2,order+1))) if n else v[0]==1
            V[k].append(v)
    result=json.loads((root/"series.json").read_text(encoding="utf8"))
    print("verified counts",counts)
    for k,v in V.items():
        lam,log=ratio_series(v)
        assert lam==unpack(result[k]["lambda"],order)
        assert log==unpack(result[k]["mass"],order)
        weight=sum(abs(x)*Q(3,2)**n*Q(1,125)**j
                   for n,row in enumerate(v) for j,x in enumerate(row) if j)
        assert weight<Q("0.0002")
        known={"A1":[2,Q(-98,3),Q(-20984,405),Q(-151496,243)],
               "E":[2,Q(-26,3),Q(13036,405),Q(-28052,243)]}
        assert log[2:9:2]==known[k][:min(order//2,4)]
        print(k,"weighted sum",float(weight),"mass",[str(x) for x in log[2::2]])
    return result,V


def example(series):
    """An interval for the mass, independent of floating-point logarithms."""
    def logbound(z):
        f=sum(2*z**(2*j+1)/(2*j+1) for j in range(28))
        return f,f+2*z**57/(57*(1-z*z))
    a,b=logbound(Q(1,3))
    c,d=logbound(Q(1,9))
    left=12*(3*a+c)
    right=12*(3*b+d)
    u=Q(1,1000)
    error=Q("0.142")*(125*u)**18/(1-(125*u)**2)
    def decimal(n):
        return f"{n//10**16}.{n%10**16:016d}"
    for k in ("A1","E"):
        value=sum(Q(t)*u**int(i) for i,t in series[k]["mass"].items())
        lo=(left+value-error)*10**16
        hi=(right+value+error)*10**16
        print(k,decimal(lo//1),decimal(-(-hi//1)))


def main():
    if not __debug__:
        raise RuntimeError("Disable Python optimization")
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path(__file__).with_name("data"))
    p.add_argument("--geometry",action="store_true")
    p.add_argument("--compared",type=Path)
    args=p.parse_args()
    bessel(16)
    constants()
    collision()
    check_envelope(args.data/"positive14.json")
    result,values=data(args.data,16)
    example(result)
    expected=json.loads((args.data/"shapes.json").read_text(encoding="utf8"))
    if args.geometry:
        assert geometry(16)==expected
    if args.compared:
        other=args.compared
        H=json.loads((other/"n0.json").read_text(encoding="utf8"))["order"]
        assert 2<=H<=16 and H%2==0
        z,v=data(other,H,dual=False)
        for k in values:
            for n,row in enumerate(v[k]):
                assert row==values[k][n][:H+1]
        print("recomputed slab tables agree",H)
    print("verification completed")


if __name__=="__main__":
    main()
