"""Exact finite checks for the Hamiltonian note.

Run python check_bounds.py. No external packages, external services or input data.
These checks cover arithmetic and finite geometry. Uniformity needs the paper.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, product


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def casimir(n):
    return F(n * (n + 2), 3)


def spins(cap=32):
    for n, m in product(range(cap + 1), repeat=2):
        cn, cm = casimir(n), casimir(m)
        den = (n + 1) * (m + 1)
        probs = [(F(k + 1, den), (cn + cm - casimir(k)) / 2)
                 for k in range(abs(n-m), n+m+1, 2)]
        require(sum(p for p, d in probs) == 1, (n, m, "probability"))
        require(sum(p*d*d for p, d in probs) == cn*cm/3, (n, m, "trace"))
        cost = sum(p*abs(d) for p, d in probs)
        require(cost <= cn*cm/2, (n, m, "gamma"))
        beta_cost = 2*cn*cm/den
        require(cost <= beta_cost, (n, m, "beta"))
        if min(n,m)==1:
            require(all(2*p*abs(d)==beta_cost for p,d in probs), (n,m,"two channels"))
        if min(n,m)>=2:
            require(256*cost**2<=243*beta_cost**2, (n,m,"high-spin saving"))
        if (n,m) == (1,2):
            require(cost == F(8,9) and 4*cost**2 > cn*cm, "old weight regression")
    print(f"spin pairs: {(cap+1)**2} exact checks of trace, Casimir and beta estimates")
    print("sqrt-Casimir estimate rejected at n=1,m=2, actual cost 8/9")


def geometry(length):
    def step(x, i, s=1):
        return tuple((a+s*(j == i)) % length for j, a in enumerate(x))
    def sign(e):
        x, i = e
        return (-1)**sum(x[:i])
    def vertices(e):
        x, i = e
        return frozenset((x, step(x, i)))

    require(length >= 6 and length % 2 == 0, "allowed torus")
    faces, incident = {}, defaultdict(set)
    nodes = list(product(range(length), repeat=3))
    for x in nodes:
        for i, j in combinations(range(3), 2):
            face = x, (i, j)
            boundary = frozenset(((x,i), (step(x,i),j), (step(x,j),i), (x,j)))
            require(len(boundary)==4 and sum(sign(e)<0 for e in boundary)%2 == 1, "flip")
            faces[face] = boundary
            for e in boundary:
                incident[e].add(face)
    count = 3 * length**3
    require(len(faces)==len(incident)==count, "cell count")
    require(all(len(v)==4 for v in incident.values()), "edge incidence")
    packing = [boundary for (x,axes),boundary in faces.items()
               if axes==(0,1) and (x[0]+x[1])%2==0]
    require(6*len(packing)==count and len(set().union(*packing))==4*len(packing),
            "link-disjoint squares in successive compressions")
    for p, boundary in faces.items():
        nearby = set.union(*(incident[e] for e in boundary)) - {p}
        require(len(nearby)==12, "face degree")
        require(sum(q[1]==p[1] for q in nearby)==4, "coplanar degree")
        for q in nearby:
            ring = boundary ^ faces[q]
            require(len(ring)==6, "six exterior edges")
            valence = Counter(x for e in ring for x in vertices(e))
            require(len(valence)==6 and set(valence.values())=={2}, "ring")
    # Translate each simple 4-cycle to start at the origin. Last step is forced.
    origin=(0,0,0)
    squares={frozenset(vertices(e) for e in group) for group in faces.values()}
    steps=[(i,s) for i in range(3) for s in (1,-1)]
    seen=set()
    for walk in product(steps,repeat=3):
        path=[origin]
        for i,s in walk:
            path.append(step(path[-1],i,s))
        if len(set(path)) != 4:
            continue
        if not any(step(path[-1],i,s)==origin for i,s in steps):
            continue
        sq=frozenset(frozenset((path[i],path[(i+1)%4])) for i in range(4))
        require(sq in squares, "unexpected 4-cycle")
        seen.add(sq)
    require(len(seen)==12, "squares at a vertex")
    print(f"L={length}: {count} faces, {len(packing)} disjoint squares, center flip, "
          "4-cycles, 4+8 neighbors, six-edge boundaries OK")


def second_order():
    e = F(4)
    same = (1/e + 1/(e - 4*casimir(2)))/4
    adjacent = (F(1,4)/(e-6) + F(3,4)/(e-6-casimir(2)))/4
    far = 1/(e-8)/4
    vac = 1/(e*4)
    require((same,adjacent,far)==(F(1,40), -F(1,14), -F(1,16)), "intermediate")
    require(vac+far==0, "disconnected cancellation")
    near = vac+adjacent
    diag = same+vac+12*near
    bottom = diag+12*near
    require((diag,near,bottom)==(-F(11,560), -F(1,112), -F(71,560)), "second order")
    print(f"B diagonal {diag}, neighbor {near}, minimum {bottom}")
    return bottom


def majorant():
    r = F(1,26)
    # m(r)<1/12 by squaring. x<=1/2, y<=1/8 are simultaneous supersolutions.
    require(1-4*r > F(11,12)**2, "m bound")
    require(F(1,12)*(1+F(1,2)) == F(1,8) and (3+2*F(1,2))*F(1,8)==F(1,2), "graph")
    require(4*(1+F(1,3))*F(1,12)<1, "no missing low eigenvector")
    m,x,y = ([F(0)] for _ in range(3))
    def conv(a,b,n):
        return sum((a[j]*b[n-j] for j in range(1,n)), F(0))
    for n in range(1,33):
        m.append(F(2*(n==1))+conv(m,m,n)/2)
        y.append(m[n]+conv(m,x,n))
        x.append(3*y[n]+2*conv(x,y,n))
    coeff = [4*b for b in y]
    require(coeff[1:4] == [8,56,592], "first coefficients")
    bound = (F(1,2) - sum(coeff[j]*r**j for j in range(1,4)))/r**4
    require(bound==34632, "tail bound")
    require(sum(a*r**n for n,a in enumerate(coeff)) <= F(1,2), "partial series")
    require(F(26,4000)*F(5,4)**2<1 and 112*4*bound<4000**2, "path comparison")
    # The half-order support bound and the absence of odd powers improve
    # the data-free result by retaining the explicit fourth-order majorant.
    require(coeff[4]==7672, "fourth-order majorant")
    ratio = F(26,1000)
    require(F(7,6)**2*ratio<1, "decreasing path multiplier")
    path = coeff[4]+F(9,4)*ratio**2*(bound-coeff[4])
    require(path<7714 and 112*7714<1000**2, "refined path comparison")
    print(f"4y begins 8, 56, 592, 7672, tail constant {bound}, refined path bound 7714")
    return bound


if __name__ == "__main__":
    spins()
    for length in (6,8,10):
        geometry(length)
    b, c = second_order(), majorant()
    t=F(1,1000)
    lo, hi=4+b*t*t-c*t**4, 4+b*t*t+c*t**4
    require(F("3.99999983858")<=lo<=hi<=F("3.99999990785"), "outward rounding")
    print(f"t=1/1000, rational endpoints {lo} and {hi}")
    print("Finite checks passed; analytic arguments in the note still require review.")
