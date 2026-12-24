"""Exact finite tests for the separate-link cutoff argument.

The corner tests use monomial inner products and elementary differential
operators. They import no tensor-series implementation. The plaquette
tests enumerate possible magnetic predecessors, including channels that
may have zero amplitude. See the fixed-box asymptotic proof in the note.
"""
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb, prod


def require(condition, context):
    if not condition:
        raise ArithmeticError(context)


def linear(*terms):
    """Linear combination of integer coefficient vectors."""
    out = defaultdict(int)
    for scale, vector in terms:
        for key, value in vector.items():
            out[key] += scale*value
    return {key: value for key, value in out.items() if value}


def inner(a, b, u, v):
    # Index the two monomials by their exponents of y.
    return sum((Q(c*v.get((i,j),0),comb(a,i)*comb(b,j))
                for (i,j),c in u.items()), Q(0))


def lower(a, b, u):
    first = {(i+1,j): c*(a-i) for (i,j),c in u.items() if i<a}
    second = {(i,j+1): c*(b-j) for (i,j),c in u.items() if j<b}
    return linear((1,first),(1,second))


@cache
def basis(a,b):
    """Weight bases indexed by the coupled label, independently on each weight."""
    spaces = [dict() for _ in range(a+b+1)]
    for d in range(min(a,b)+1):
        label = a+b-2*d
        u = {(i,d-i): (-1)**i*comb(d,i) for i in range(d+1)}
        for index in range(d,d+label+1):
            require(u and all(i+j==index for i,j in u), "weight")
            for v in spaces[index].values():
                require(not inner(a,b,u,v), "pair orthogonality")
            spaces[index][label] = u
            u = lower(a,b,u)
        require(not u, "lowest weight")
    require(sum(map(len,spaces))==(a+1)*(b+1), "complete pair basis")
    return spaces


def leg(a,b,u,which,shift,y):
    """Multiply by x or y for the top channel. Contract for the other."""
    out = {}
    for key, value in u.items():
        i = key[which]
        n = (a,b)[which]
        if shift==1:
            target, factor = i+y, 1
        else:
            target, factor = (i,-(n-i)) if y else (i-1,i)
        if factor:
            ij = list(key)
            ij[which] = target
            out[tuple(ij)] = value*factor
    return out


def both(a,b,u,s,t):
    xy = leg(a+s,b,leg(a,b,u,0,s,0),1,t,1)
    yx = leg(a+s,b,leg(a,b,u,0,s,1),1,t,0)
    return linear((1,xy),(-1,yx))


def check_labels(a,b,u,label,changes):
    if not u:
        return
    weights = {i+j for i,j in u}
    require(len(weights)==1,"single output weight")
    terms = basis(a,b)[weights.pop()]
    hit = {ell for ell,v in terms.items() if inner(a,b,u,v)}
    require(hit and all(ell-label in changes for ell in hit), "corner spin selection")


@cache
def ratio(a,b,d):
    shifted = basis(a,b)[d][a+b-2*d]
    raised = both(a,b,shifted,1,1)
    return inner(a+1,b+1,raised,raised)/inner(a,b,shifted,shifted)


def check_corners(cap=6):
    count = 0
    for a,b in product(range(cap+1),repeat=2):
        for space in basis(a,b):
            for label,u in space.items():
                count += 1
                d = (a+b-label)//2
                expected = Q((d+1)*(a+b-d+2),(a+1)*(b+1))
                for s,t in product((1,-1),repeat=2):
                    if a+s<0 or b+t<0:
                        continue
                    v = both(a,b,u,s,t)
                    check_labels(a+s,b+t,v,label,{0})
                    if s==t==1:
                        require(inner(a+1,b+1,v,v)==expected*inner(a,b,u,u),
                                "raising norm on a pair weight")
                for which,s,y in product((0,1),(1,-1),(0,1)):
                    x1,x2 = a+s*(which==0), b+s*(which==1)
                    if min(x1,x2)<0:
                        continue
                    v = leg(a,b,u,which,s,y)
                    check_labels(x1,x2,v,label,{-1,1})
    print(count,"corner basis vectors, exact norm and spin selection rules")


def deficiencies(n,labels):
    out = []
    for i,label in enumerate(labels):
        a,b = n[i],n[(i+1)%4]
        if not (abs(a-b)<=label<=a+b and (a+b-label)%2==0):
            return None
        out.append((a+b-label)//2)
    return tuple(out)


def predecessors(n,labels):
    # Same plaquette, apart from the unique all-raising input.
    for increments in product((0,2),repeat=4):
        if any(increments):
            yield tuple(a+i for a,i in zip(n,increments)),labels
    # No common link.
    yield tuple(a+1 for a in n),labels
    # An adjacent face acts on one leg at each end of the common link.
    for e,sign,s,t in product(range(4),(1,-1),(1,-1),(1,-1)):
        modified = list(labels)
        modified[e-1] += s
        modified[e] += t
        yield tuple(a+1+sign*(i==e) for i,a in enumerate(n)),tuple(modified)


def check_predecessors(cap=3):
    blocks,steps = 0,0
    for n in product(range(cap+1),repeat=4):
        corners = tuple(zip(n,n[1:]+n[:1]))
        for d in product(*(range(min(a,b)+1) for a,b in corners)):
            blocks += 1
            labels = tuple(a+b-2*v for (a,b),v in zip(corners,d))
            alpha2 = Q(1,4)*prod(Q(a+1,a+2) for a in n)
            alpha2 *= prod(ratio(a,b,v) for (a,b),v in zip(corners,d))
            formula = Q(prod((v+1)*(a+b-v+2) for (a,b),v in zip(corners,d)),
                        4*prod((a+1)*(a+2) for a in n))
            require(alpha2==formula and alpha2>=Q(prod(v+1 for v in d),4*(max(n)+1)**4),
                    "all-raising plaquette norm")
            if not any(labels):
                require(alpha2==Q(1,4), "simple trace loop")
            target = tuple(a+1 for a in n)
            require(deficiencies(target,labels)==tuple(v+1 for v in d),
                    "electric increment")
            for m,l in predecessors(n,labels):
                after = deficiencies(m,l)
                if after is None:
                    continue
                steps += 1
                require(sum(m)>=sum(n)+2, "rising magnetic grade")
                require(all(x<=y for x,y in zip(d,after)), "monotone corner counts")
                require(sum(x<y for x,y in zip(d,after))>=2, "two marked corners")
    print(blocks,"plaquette blocks and",steps,"allowed magnetic predecessor types")


def check_commutators(cap=10):
    """Expand the exterior-power identity in free noncommuting variables.

    X is the shifted full operator and B is the local part removed from it.
    Keeping every word separate also checks ordering after compression.
    """
    operators = [{"":1}]
    for m in range(1,cap+1):
        next_op = defaultdict(int)
        for word,value in operators[-1].items():
            next_op["X"+word] += value
            next_op[word+"X"] -= value
            next_op["B"+word] -= value
        operators.append({w:v for w,v in next_op.items() if v})
        result = defaultdict(int)
        for i,op in enumerate(operators):
            for word,value in op.items():
                result[word+"X"*(m-i)] += comb(m,i)*value
        expected = {"".join(w):(-1)**w.count("B") for w in product("XB",repeat=m)}
        require(result==expected, "noncommutative exterior-power identity")
    print("exterior Hamiltonian identity checked as free words through degree",cap)


if __name__=="__main__":
    check_corners()
    check_predecessors()
    check_commutators()
