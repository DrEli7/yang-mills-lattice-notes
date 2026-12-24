"""A local, multivariate expansion for the physical band.
The root plaquette is fixed. An order n matrix entry uses a closed mod-two
list of n+2 faces, including input and output. All calculations use fractions.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import cache, lru_cache
from itertools import combinations, product
from time import perf_counter
import spin_series as sp
from excited import p_info, e3


ROOT = (0,0,0,0,1)
AXES = tuple(combinations(range(3),2))
ZERO = (0,0,0)
GROUP = tuple(product(((0,1,2),(1,0,2)),product((0,1),repeat=3)))


def shift(x,i,d):
    p = list(x)
    p[i] += d
    return tuple(p)


@cache
def sides(f):
    *p,i,j = f
    return frozenset(((tuple(p),i),(tuple(p),j),(shift(p,i,1),j),(shift(p,j,1),i)))


@cache
def neighbors(f):
    out = set()
    for p,i in sides(f):
        for j in range(3):
            if i!=j:
                a,b = sorted((i,j))
                out.add((*p,a,b))
                out.add((*shift(p,j,-1),a,b))
    out.remove(f)
    assert len(out)==12
    return frozenset(out)


def box(p):
    return tuple(sorted((*q,i,j) for i,j in AXES for q in (p,shift(p,3-i-j,1))))


@cache
def boxes(f):
    *p,a,b = f
    return (tuple(p),shift(p,3-a-b,-1))


@cache
def transform(f,s):
    order,flip = GROUP[s]
    a,b = sorted(order.index(i) for i in f[3:])
    pos = tuple((int(i!=2)-int(i in (a,b))-f[j] if flip[i] else f[j])
                for i,j in enumerate(order))
    return (*pos,a,b)


def extend(clusters,twice):
    out = set()
    for fs in clusters:
        frontier = set(fs).union(*(neighbors(f) for f in fs))
        for f in frontier:
            out.add(tuple(sorted(fs+(f,)*twice)))
    return out


def candidates(n):
    assert n in (2,4,6,8)
    # Empty odd part. All faces occur in pairs.
    lists = {(ROOT,ROOT)}
    for _ in range(n//2):
        lists = extend(lists,2)
    if n>=4:
        # Odd part is one cube. Grow from it, then translate each root copy.
        cubes = {box(ZERO)}
        for _ in range((n-4)//2):
            cubes = extend(cubes,2)
        for fs in cubes:
            for p in set(fs):
                if p[3:]==ROOT[3:]:
                    lists.add(tuple(sorted((f[0]-p[0],f[1]-p[1],f[2]-p[2],f[3],f[4])
                                           for f in fs)))
    if n==8:
        # Odd part may also be the boundary of a pair of neighboring cubes.
        for i in range(3):
            fs = set(box(ZERO))^set(box(shift(ZERO,i,1)))
            for p in fs:
                if p[3:]==ROOT[3:]:
                    lists.add(tuple(sorted((f[0]-p[0],f[1]-p[1],f[2]-p[2],f[3],f[4])
                                           for f in fs)))
    return lists


def representatives(n):
    todo = candidates(n)
    size = len(todo)
    saved = []
    for fs in sorted(todo):
        if fs not in todo:
            continue
        reps = {}
        for s in range(len(GROUP)):
            h = tuple(sorted(transform(f,s) for f in fs))
            reps[h] = s
        assert set(reps)<=todo
        saved.append((fs,tuple(reps.values())))
        todo.difference_update(reps)
    assert not todo
    return size,saved


@cache
def trace(f):
    *p,i,j = f
    g,c = sp.face(i,j)
    return tuple((*sp.plus(p,q),u) for *q,u in g),8*c


@lru_cache(maxsize=2500)
def splits(fs):
    distinct = sorted(Counter(fs).items())
    out = []
    for lengths in product(*(range(m+1) for f,m in distinct)):
        l = []
        r = []
        for (f,m),n in zip(distinct,lengths):
            l.extend([f]*n)
            r.extend([f]*(m-n))
        if l:
            out.append((tuple(l),tuple(r)))
    return tuple(out)


@lru_cache(maxsize=10000)
def connected(fs):
    rem = set(fs)
    done = {rem.pop()}
    while rem:
        add = rem.intersection(set.union(*(set(neighbors(f)) for f in done)))
        if not add:
            return False
        rem -= add
        done |= add
    return True


@lru_cache(maxsize=16000)
def marks(g):
    return {(p,i):n for *q,u in g for p in (tuple(q),)
            for i,n in enumerate(sp.labels[u][::2]) if n}


@lru_cache(maxsize=25000)
def grad(g,h,caps):
    # Here relative positions are fixed. Restore Gamma from A^{-1} Q Gamma.
    return tuple((z,v*e3(z)/3) for _,z,v in
            sp.interactions(g,h,sp.edge_sets(g),sp.edge_sets(h),located=True,
                            aligned=True,limits=dict(caps)))


def solve(fs,trim=True):
    total = Counter(e for f in fs for e in sides(f))
    assert all(n%2==0 for n in total.values())
    order = len(fs)-2
    logs = {}
    responses = {}

    def budget(src):
        rest = total.copy()
        for f in src:
            rest.subtract(sides(f))
        assert min(rest.values())>=0
        return rest

    def ok(g,rem):
        return (not trim) or all(k<=rem[e] for e,k in marks(g).items())

    def couple(g,h,rem):
        u,v = marks(g),marks(h)
        if u.keys().isdisjoint(v):
            return ()
        if not trim:
            return grad(g,h,())
        caps = []
        for e,n in u.items():
            m = v.get(e,0)
            lim = rem[e]
            if abs(n-m)>lim:
                return ()
            if n+m>lim:
                caps.append((e,lim))
        for e,m in v.items():
            if e not in u and m>rem[e]:
                return ()
        return grad(g,h,tuple(caps))

    def ground(src):
        if src in logs:
            return logs[src]
        if len(src)==1:
            g,c = trace(src[0])
            return {g:c/8}
        if not connected(src):
            return {}
        rem = budget(src)
        data = defaultdict(Q)
        for l,r in splits(src):
            if not r or l>r:
                continue
            mult = 1 if l==r else 2
            for g,a in ground(l).items():
                for h,b in ground(r).items():
                    for z,v in couple(g,h,rem):
                        if ok(z,rem):
                            data[z] += 3*mult*a*b*v/e3(z)
        logs[src] = {g:v for g,v in data.items() if v}
        return logs[src]

    def tagged(p,src):
        key = p,src
        if key in responses:
            return responses[key]
        if not src:
            g,c = trace(p)
            return {g:c},{}
        if not connected((p,)+src):
            return {},{}
        rem = budget((p,)+src)
        col = defaultdict(Q)
        data = defaultdict(Q)
        for l,r in splits(src):
            table = ground(l)
            if table:
                for h,b in tagged(p,r)[0].items():
                    for g,a in table.items():
                        for z,v in couple(h,g,rem):
                            if not ok(z,rem):
                                continue
                            if e3(z)==12:
                                q,t = p_info(z)
                                col[q] -= 2*a*b*v*t
                            elif len(src)<order:
                                data[z] += 6*a*b*v/(e3(z)-12)
            if r and len(l)%2==0 and len(src)<order:
                for q,c in tagged(p,l)[1].items():
                    if c:
                        for z,v in tagged(q,r)[0].items():
                            if ok(z,rem):
                                data[z] += 3*v*c/(e3(z)-12)
        responses[key] = ({g:v for g,v in data.items() if v},
                          {q:v for q,v in col.items() if v})
        return responses[key]

    out = {}
    work = list(fs)
    work.remove(ROOT)
    for q in sorted(set(work)):
        src = work.copy()
        src.remove(q)
        val = tagged(ROOT,tuple(src))[1].get(q,Q(0))
        if val:
            out[q] = val
    return out


def column(n,trim=True,report=0):
    start = perf_counter()
    size,tasks = representatives(n)
    out = defaultdict(Q)
    for j,(fs,syms) in enumerate(tasks,1):
        col = solve(fs,trim)
        for s in syms:
            for p,v in col.items():
                out[transform(p,s)] += v
        if report and j%report==0:
            print('progress',j,len(tasks),'seconds',round(perf_counter()-start,2),flush=True)
    out = {g:v for g,v in out.items() if v}
    print('rooted order',n,'lists',size,'symmetry classes',len(tasks),'entries',len(out),
          'sum',sum(out.values()),'abs sum',sum(map(abs,out.values())),
          'seconds',round(perf_counter()-start,3),flush=True)
    return out


if __name__=='__main__':
    import sys
    for k in range(2,(int(sys.argv[1]) if len(sys.argv)>1 else 6)+1,2):
        a = column(k,report=200)
        if k==2:
            assert sum(a.values())==Q(-71,560)
        if k==4:
            assert sum(a.values())==Q(-12097402853,150678528000)
            assert column(k,False)==a
        print('diagonal',a.get(ROOT),'maximum',max(a.values()),'minimum',min(a.values()))
