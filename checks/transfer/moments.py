"""Four-dimensional Wilson SU(2) slab moments, with independent time cuts."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache,lru_cache
from itertools import product
from math import comb,prod
from support import sides,normal
from couplings import labels,join,primitive,EMPTY
from formal import S,propagation

Z=(0,0,0)
ZERO=Q(0)


@cache
def corner(i,j,k):
    """The k-th power of the alternating form on a pair of legs."""
    lab=tuple(k if a in (i,j) else 0 for a in range(6))
    D={}
    for l in range(k+1):
        t=[0]*6
        t[i],t[j]=k-l,l
        D[tuple(t)]=(-1)**l*comb(k,l)
    return primitive(lab,D)


def step(x,j):
    y=list(x)
    y[j//2]+=1-2*(j%2)
    return tuple(y)


@cache
def corners(f,k):
    p=tuple(j//2 for j in f)
    i,j=[a for a in range(3) if a!=normal(f)]
    path=[2*i,2*j,2*i+1,2*j+1]
    r=[]
    # i-th side joins corners i and i+1.
    for m,d in enumerate(path):
        prev=path[m-1]^1
        u,c=corner(prev,d,k)
        q=step(p,d)
        e=tuple(a+b for a,b in zip(p,q))
        r.append((p,prev,d,u,c,e))
        p=q
    assert set(a[-1] for a in r)==set(sides(f))
    return tuple(r)


@cache
def apply_local(old,u,prev,nxt,left,right):
    lab=list(labels[old])
    lab[prev]=left
    lab[nxt]=right
    return join(old,u,tuple(lab))


@lru_cache(120000)
def trace_product(graph,f,k,rem):
    """Multiply by chi_k on a square. rem is the remaining degree per side."""
    g=dict(graph)
    cp=corners(f,k)
    old=[g.get(x,EMPTY) for x,*_ in cp]
    choices=[]
    for m,(_,prev,d,_,_,_) in enumerate(cp):
        v=labels[old[m]][d]
        choices.append(range(abs(v-k),min(v+k,rem[m])+1,2))
    if not all(choices):
        return ()
    ans=[]
    for a in product(*choices):
        z=Q(1)
        h=g.copy()
        for m,(x,i,j,u,c,e) in enumerate(cp):
            v,t=apply_local(old[m],u,i,j,a[m-1],a[m])
            if not t:
                break
            z*=c*t
            if v:
                h[x]=v
            else:
                h.pop(x,None)
        else:
            ans.append((tuple(sorted(h.items())),z))
    return tuple(ans)


@lru_cache(120000)
def signature(graph):
    return tuple(sorted(n for x,u in graph for n in labels[u][::2] if n))


def penalty(q):
    # Any nonzero cut degree is >=4 and even. To reach >=6 in the
    # log product a 4 must combine with at least 4 more.
    return 2 if q==0 else 4 if q==4 else q-4


@cache
def splits(n,m):
    if n==0:
        return ((m,),)
    return tuple((i,)+B for i in range(m+1) for B in splits(n-1,m-i))


@cache
def choices(n,m,exposed):
    """One spatial face, coefficients of u^m allocated over n+1 time slices."""
    out=[]
    for sizes in splits(n,m):
        if exposed and 2*max(sizes)>m and m<3:
            continue
        seq=[[(k,(k+1)*S[k][j]) for k in range(j+1) if S[k][j]]
             for j in sizes]
        for a in product(*seq):
            spins=tuple(x for x,v in a)
            if exposed and 2*max(spins)>sum(spins):
                continue
            out.append((spins,prod(v for x,v in a),sizes[0],sizes[-1]))
    return tuple(out)


@lru_cache(120000)
def path_moment(stages,budget,full):
    """Coefficient vector in all time variables for a specified spin assignment."""
    n=len(stages)-1
    rem=Counter()
    maximum={}
    for stage in stages:
        for f,k in stage:
            for e in sides(f):
                rem[e]+=k
                maximum[e]=max(maximum.get(e,0),k)
    if any(count%2 or count<2*maximum[e] for e,count in rem.items()):
        return ()
    # Residual parity imposes a lower bound on the total irrep degree.
    if n:
        before=set()
        least=0
        for stage in stages[:-1]:
            for f,k in stage:
                if k%2:
                    before.symmetric_difference_update(sides(f))
            least+=max(2,len(before)-4)
        if least>budget:
            return ()
    states={((),(),0):Q(1)}
    for j,stage in enumerate(stages):
        for f,k in stage:
            remain=[]
            for x,i,d,u,c,e in corners(f,k):
                rem[e]-=k
                remain.append(rem[e])
            remain=tuple(remain)
            tmp=defaultdict(Q)
            for (g,p,cost),v in states.items():
                for h,w in trace_product(g,f,k,remain):
                    tmp[h,p,cost]+=v*w
            states=tmp
            if not states:
                return ()
        if j<n:
            tmp=defaultdict(Q)
            for (g,p,cost),v in states.items():
                if full and not g:
                    continue
                for degree,w in propagation(signature(g)):
                    assert degree%2==0 and degree!=2
                    added=penalty(degree)
                    if cost+added+2*(n-j-1)>budget:
                        continue
                    if full and degree<6:
                        continue
                    tmp[g,p+(degree,),cost+added]+=v*w
            states=tmp
    assert all(not g for g,p,h in states)
    return tuple((p,v) for (g,p,h),v in states.items() if v)


def short_budget(budget,n):
    # A factor with a zero-time cut needs at least 4 more spatial
    # powers to fill that cut. A factor with a 4-cut needs at least
    # 2 more and spends at least 2 of the extra time budget.
    return budget<2*n+4


def eligible(q,budget):
    need=4 if 0 in q else 2 if 4 in q else 0
    return sum(map(penalty,q))+need<=budget


def admissible(choices,n,width,budget,fast=True):
    """Enumerate strictly necessary temporal parity masks.
    If NumPy >=2 is available, the large Cartesian products use its
    integer vector operations. Otherwise the scalar loop is equivalent.
    """
    low=(1<<width)-1
    full=short_budget(budget,n)
    total=prod(map(len,choices))
    if fast and total>=2500 and n and width<=63:
        try:
            import numpy as np
        except ImportError:
            np=None
        if np is not None and hasattr(np,"bitwise_count"):
            divider=min(range(len(choices)+1),
                        key=lambda j:abs(prod(map(len,choices[:j]))-prod(map(len,choices[j:]))))
            def partial(row):
                items=[]
                for terms in product(*row):
                    rev=p=l=r=0
                    for state in terms:
                        rev=rev or state[5]
                        p^=state[4]
                        l+=state[0][0]
                        r+=state[0][-1]
                    items.append((terms,rev,l,r,*[(p>>(j*width))&low for j in range(n)]))
                return items
            X=partial(choices[:divider])
            Y=partial(choices[divider:])
            def data(tbl,ix):
                return np.fromiter((row[ix] for row in tbl),
                                   dtype=np.uint64 if ix>=4 else np.int16,count=len(tbl))
            yc=[None]+[data(Y,i)[None,:] for i in range(1,4+n)]
            batch=max(1,300000//len(Y))
            for start in range(0,len(X),batch):
                group=X[start:start+batch]
                def col(j):
                    return data(group,j)[:,None]
                signs=2*col(1)+yc[1]
                ok=signs<=0
                if full:
                    ok&=col(2)+yc[2]>=2
                    ok&=col(3)+yc[3]>=2
                extra=np.zeros(ok.shape,dtype=np.int16)
                for j in range(4,4+n):
                    c=np.bitwise_count(col(j)^yc[j]).astype(np.int16)
                    if full:
                        extra+=np.where(c<6,2,c-6)
                    else:
                        extra+=np.maximum(c-6,0)
                ok&=extra<=budget-2*n
                for i,j in zip(*np.nonzero(ok)):
                    yield group[i][0]+Y[j][0],int(signs[i,j])
            return
    for terms in product(*choices):
        rev=parity=left=right=0
        for state in terms:
            rev=rev or state[5]
            if rev>0:
                break
            parity^=state[4]
            left+=state[0][0]
            right+=state[0][-1]
        if rev>0 or full and n and (left<2 or right<2):
            continue
        extra=0
        for j in range(n):
            c=(parity&low).bit_count()
            extra+=2 if full and c<6 else max(0,c-6)
            parity>>=width
        if extra+2*n<=budget:
            yield terms,rev


def moment(A,n,order,positive=False):
    """Z_M. Keep endpoint tags to obtain the scalar and tensor sums at k=0."""
    m=len(A)
    faces=sorted(Counter(A).items())
    degree=Counter(e for f,mul in faces for e in sides(f))
    options=[]
    for f,mul in faces:
        free=any(degree[e]==1 for e in sides(f))
        opt=choices(n,mul,free)
        if not opt:
            return {}
        options.append(opt)
    budget=order+2-m
    full=short_budget(budget,n)
    out=defaultdict(Q)
    # Fast necessary conditions from the parity of every cut and a
    # pair of source caps. Encoding consecutive cut masks in one int
    # keeps these tests independent of the SU(2) multiplication code.
    code={e:1<<j for j,e in enumerate(degree)}
    width=len(code)
    enhanced=[]
    for (f,mul),opt in zip(faces,options):
        msk=sum(code[e] for e in sides(f))
        tagged=[]
        for spins,v,a0,b0 in opt:
            key=0
            total=0
            for j,k in enumerate(spins[:-1]):
                total+=k
                if total%2:
                    key|=msk<<(j*width)
            p=(spins,a0,b0)
            q=(spins[::-1],b0,a0)
            tagged.append((spins,v,a0,b0,key,(p>q)-(p<q)))
        enhanced.append(tagged)
    for terms,rev in admissible(enhanced,n,width,budget):
        stages=tuple(tuple((f,t[0][j]) for (f,mul),t in zip(faces,terms) if t[0][j])
                        for j in range(n+1))
        vals=path_moment(stages,budget,full)
        if not vals:
            continue
        a=[0,0,0]
        b=[0,0,0]
        mult=Q(1)
        for (f,mul),(_,v,l,r,_,_) in zip(faces,terms):
            a[normal(f)]+=l
            b[normal(f)]+=r
            mult*=v
        a,b=tuple(a),tuple(b)
        for q,w in vals:
            if eligible(q,budget):
                # In the unsigned bound take absolute values before
                # aggregating different possible endpoint locations.
                value=abs(w*mult) if positive else w*mult
                out[q,a,b]+=value
                if rev<0:
                    out[q[::-1],b,a]+=value
    return {k:v for k,v in out.items() if v}
