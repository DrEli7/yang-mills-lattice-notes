"""Tagged plaquette in the invariant graph over the energy-four subspace.
Full column in absolute coordinates, with no spatial orbit compression.
All matrix entries are fractions.
"""
from fractions import Fraction as Q
from collections import defaultdict
from math import prod
from time import perf_counter
import spin_series as sp
from cubic_series import permute_vertex


def e3(g):
    return sum(sp.energy3[u] for *_,u in g)


def translate(g,q):
    x,y,z,i,j = q
    order0 = (i,j,3-i-j)
    order = tuple(order0.index(a) for a in range(3))
    out = []
    sign = 1
    for p in g:
        h,f = permute_vertex(p[-1],order,(0,0,0))
        sign *= f
        out.append((p[order[0]]+x,p[order[1]]+y,p[order[2]]+z,h))
    return tuple(sorted(out)),sign


def p_info(g):
    assert e3(g)==12 and len(g)==4
    base = tuple(map(min,zip(*g)))[:3]
    i,j = (a for a in range(3) if max(p[a] for p in g)>base[a])
    x,c = sp.face(i,j)
    assert x==tuple((a-base[0],b-base[1],z-base[2],u) for a,b,z,u in g)
    return (*base,i,j), 8*c


def xnorm(data):
    # ||B X_j||_{F->F} / 4 for input trace, of norm 4.
    return sum((abs(z)*sum(sp.betas[u] for *_,u in g)*
                sp.ceilroot(prod(sp.norm2[u] for *_,u in g))/16
                for g,z in data.items()),Q(0))


def branch(raw,order=4,*,verbose=True,response_at_last=False):
    assert order%2==0 and order<=len(raw)-1
    face,c = sp.face(0,1)
    xx = [{face:8*c}]
    kk = [{}]
    norms = [Q(0)]
    start = perf_counter()
    for n in range(1,order+1):
        need_response = (n<order or response_at_last)
        col = defaultdict(Q)
        response = defaultdict(Q)
        for j in range(n):
            hlist = [(h,d,sp.edge_sets(h)) for h,d in raw[n-j].items()]
            for g,v in xx[j].items():
                eg = sp.edge_sets(g)
                for h,d,eh in hlist:
                    for _,out,z in sp.interactions(g,h,eg,eh,located=True,face_only=not need_response):
                        E = e3(out)
                        if E==12:
                            q,f = p_info(out)
                            col[q] -= 8*v*d*z*f
                        else:
                            assert E>=18 and need_response
                            response[out] += 2*v*d*z*E/(E-12)
        kk.append({q:v for q,v in col.items() if v})
        if n%2:
            assert not kk[n]
        if need_response:
            for j in range(1,n):
                for q,v in kk[n-j].items():
                    for g,c in xx[j].items():
                        a,sign = translate(g,q)
                        response[a] += 3*c*sign*v/(e3(g)-12)
            xx.append({g:v for g,v in response.items() if v})
            norms.append(xnorm(xx[n]))
        if verbose:
            print('order',n,'K entries',len(kk[n]),'row sum',sum(kk[n].values()),
                  'abs sum',sum(map(abs,kk[n].values())),
                  'X atoms',len(xx[n]) if need_response else None,
                  'rounded X bound',float(norms[n]) if need_response else None,
                  'seconds',round(perf_counter()-start,3),flush=True)
    assert kk[2][(0,0,0,0,1)]==Q(-11,560)
    assert sum(kk[2].values())==Q(-71,560)
    assert len(kk[2])==13
    assert sum(map(abs,kk[2].values()))==Q(71,560)
    return xx,kk,norms


if __name__=='__main__':
    from collections import Counter
    raw = sp.run(4)
    xx,kk,norms = branch(raw,4)
    print('X weights',norms)
    print('K4 classes',Counter(kk[4].values()))
