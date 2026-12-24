"""Short exact formal power series. Variable u = I_2(beta)/I_1(beta)."""
from fractions import Fraction as Q
from functools import cache
from math import factorial
N=20


def poly(d):
    return tuple(map(Q, list(d)[:N+1]+[0]*(N+1-len(d))))


ONE=poly([1])
ZERO=poly([])
U=poly([0,1])


def plus(*xs):
    return tuple(map(sum,zip(*xs)))


def scale(v,a):
    return tuple(x*a for x in v)


@cache
def times(a,b):
    z=[Q(0)]*(N+1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b[:N+1-i]):
                if y:
                    z[i+j]+=x*y
    return tuple(z)


def power(a,n):
    z=ONE
    for _ in range(n):
        z=times(z,a)
    return z


def inverse(x):
    assert x[0]
    z=[1/x[0]]
    for i in range(1,N+1):
        z.append(-sum(x[j]*z[i-j] for j in range(1,i+1))/x[0])
    return tuple(z)


def log1(x):
    assert x[0]==1
    y=plus(x,scale(ONE,-1))
    return plus(*(scale(power(y,j),Q((-1)**(j+1),j)) for j in range(1,N+1)))


def deriv(x):
    return poly([i*x[i] for i in range(1,N+1)])


def compose(a,b):
    assert b[0]==0
    z=ZERO
    for c in a[::-1]:
        z=times(z,b)
        if c:
            z=plus(z,scale(ONE,c))
    return z


def basic(n):
    # I_{n+1}(beta)/(beta/2)
    return tuple(Q(1,2**i*factorial((i-n)//2)*factorial((i+n)//2+1))
                 if i>=n and (i-n)%2==0 else Q(0) for i in range(N+1))


def build():
    ratios=[times(basic(n),inverse(basic(0))) for n in range(N+1)]
    beta=scale(U,4)
    for n in range(3,N+1,2):
        v=compose(ratios[1],beta)
        beta=plus(beta,scale(power(U,n),-4*v[n]))
    s=tuple(compose(x,beta) for x in ratios)
    assert s[0]==ONE and s[1]==U
    du=inverse(deriv(beta))
    ddu=times(du,deriv(du))
    return s,du,ddu,beta


S,DU,DDU,BETA=build()


@cache
def propagation(labels):
    f=ONE
    for k in labels:
        f=times(f,S[k])
    return tuple((i,v) for i,v in enumerate(f) if v)


def short(a,k=12):
    return {i:str(x) for i,x in enumerate(a[:k+1]) if x}


if __name__=='__main__':
    print("beta",short(BETA))
    print("4 du/dbeta",short(scale(DU,4)))
    for i in range(1,6):
        print(i,short(S[i]))
