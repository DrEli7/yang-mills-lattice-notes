"""Independent finite tests for the cubic pressure comparison."""
from decimal import Decimal as D, localcontext
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import isqrt

if not __debug__:
    raise RuntimeError("Enable assertions")

def mul(a,b):
    return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]

def tr(a):
    return sum(row[i] for i,row in enumerate(a))

def root(q):
    n,d=isqrt(q.numerator),isqrt(q.denominator)
    assert n*n==q.numerator and d*d==q.denominator
    return Fraction(n,d)

# An entrywise positive Gram matrix couples two opposite time layers.
# Square the trace to avoid approximating the common square root of Z.
count=0
for n,k in product((2,3,4,6),(1,2,5)):
    a=[[1+((i+3)*(j+1)+k*j)%7+int(i==j)*k for j in range(n)] for i in range(n)]
    m=mul(a,list(zip(*a)))
    b=m
    for t in range(2,10):
        b=mul(b,m)
        if t<3:
            continue
        z=tr(mul(b,b))
        law=[[Fraction(x*x,z) for x in row] for row in b]
        assert sum(map(sum,law))==1
        assert sum(root(law[i][i]*law[j][j]) for i in range(n) for j in range(n))==Fraction(tr(b)**2,z)
        assert tr(b)**2 >= z
        count+=1
print(count,'exact opposite-layer trace checks passed')

# Three diagonal sectors with multiplicities 1, mult, 3. Bulk shifts cancel.
with localcontext() as ctx:
    ctx.prec=70
    count=0
    for mult,scale,base in product((1,13,10**9),(1,2,10,30,1000),(0,23,-19)):
        @lru_cache(None)
        def F(v):
            r=D(v)/10**6*scale
            return (1+mult*(-r).exp()+3*(-4*r).exp()).ln()+base*v
        for t in (3,6,11,16,20):
            l=2*t
            defect=lambda k: 16*F(k**4)-F((2*k)**4)
            x=2*F(t*l**3)-F(l**4)
            tol=D('1e-57')
            assert x>=-tol and x<=defect(t)+tol
            assert -tol<=defect(l)<=65*x+tol
            count+=1
    print(count,'diagonal sector and bulk normalization checks passed')

# Boundary check for the abstract trace comparison in the README.
# In units log(m), m integer >= 2, take log Z = product(n) - product(n-3)
# for all four lengths >= 3. Fixing a triple, put V=prod(s), W=prod(s-3).
# Then Z(v;s)=m^(3W) [m^(V-W)]^v is a trace with integer multiplicities.
# This is an abstract positive trace. No Wilson realization is asserted.
from math import prod
def exponent(ns):
    return prod(ns)-prod(n-3 for n in ns)
for triple in product((3,4,6,12),repeat=3):
    V,W=prod(triple),prod(n-3 for n in triple)
    for v in (3,4,6,12):
        assert exponent((v,)+triple)==3*W+v*(V-W)
def defect_units(s):
    return 16*exponent((s,)*4)-exponent((2*s,)*4)
x=2*exponent((3,6,6,6))-exponent((6,)*4)
assert x==81==defect_units(3)
assert defect_units(6)==5265==65*x
print("Abstract positive trace at t=3 attains both comparisons, x/log(m)=81, D6/log(m)=5265.")

# The same finite trace family gives a check at arbitrarily large t.
# With a=2t-3, (2a+3)^4-16a^4 = 96a^3+216a^2+216a+81.
# Divide by 3a^3. The ratio tends to 32 strictly from above.
for t in [*range(3,1001),10**6,10**12]:
    a=2*t-3
    x=2*exponent((t,2*t,2*t,2*t))-exponent((2*t,)*4)
    assert x==3*a**3
    q=Fraction(defect_units(2*t),x)
    assert q==32+Fraction(72,a)+Fraction(72,a*a)+Fraction(27,a**3)
    assert 32<q<=65 and x<=defect_units(t)
print("1000 exact checks through t=10^12, ratio strictly above 32 and at most 65.")
