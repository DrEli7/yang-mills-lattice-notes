"""Exact scalar checks for the strong-coupling note.
The cached coefficients are in data/. Use reproduce.py and check_band.py
to redo the underlying sums, which take longer. Run without python -O.
"""
from fractions import Fraction as Q
from itertools import combinations_with_replacement
from math import isqrt
import json
from pathlib import Path
from check_band import load

if not __debug__:
    raise RuntimeError("Proof checks require Python without -O.")
HERE = Path(__file__).resolve().parent
REF = HERE/'data'
END = 64
RHO = Q(26,15)
RHO0 = Q(37,20)
SCALE = 10**20


def ceil(x):
    return -(-x.numerator//x.denominator)


def upward(x):
    return Q(ceil(x*SCALE),SCALE)


def sqrt_floor(x):
    return Q(isqrt((x.numerator*SCALE**2)//x.denominator),SCALE)


def sqrt_ceil(x):
    d = sqrt_floor(x)
    return d if d*d==x else d+Q(1,SCALE)


def val(a,t):
    return sum((z*t**i for i,z in enumerate(a)),Q(0))


def conv(a,b,n):
    return sum((a[i]*b[n-i] for i in range(1,n)),Q(0))


def convolution_sum(a,b,t):
    return sum((conv(a,b,n)*t**n for n in range(2,END+1)),Q(0))


def scalar_data():
    data = json.loads((REF/'ground.json').read_text(encoding='utf8'))
    a = list(map(Q,('0','2','161/104','2.180785','3.667965','6.708303',
                    '12.829185','27.467653')))
    assert [i['orbits'] for i in data['merged']]==[1,5,35,526,10943,305270]
    casimir = list(map(Q,('0','2','27/16','2.470792','4.252043','7.895828','15.273934')))
    for j,d in enumerate(data['merged'],1):
        assert j==d['order'] and Q(d['beta'])<=a[j]
        assert 0<Q(d['beta'])<=Q(d['c'])<=casimir[j]
    assert len(data['split7'])==3 and sum(map(Q,data['split7']))<=a[7]
    for n in range(8,END+1):
        a.append(upward((1-Q(4,27*n+24))*conv(a,a,n)/2))
    return a


def ground_bound(a,t):
    p = val(a,t)
    c = (p*p-convolution_sum(a,a,t))/2
    d = (1-p)**2-2*c
    assert p<1 and 0<=c and d>0
    z = sqrt_floor(d)
    m = 1-z
    assert p<=m<1
    return m,p,d


def gap_test(a,t,side,trial):
    m,p,d = ground_bound(a,t)
    even = val([c if i%2==0 else 0 for i,c in enumerate(a)],t)
    odd = p-even
    tau = m-p
    # Drop the favourable PD_2 P diagonal for a monotone interval test.
    alpha = (even-a[2]*t*t+tau)/6
    omega = max(t/16+(odd-2*t+tau)/8, (even+tau)/8)
    r3 = sqrt_ceil(Q(3))
    z = 1-m
    q = min(z-trial/side,z+(8*m/9-trial)/6,
            z+((3-r3)*t-trial)/6,z+(4*(2-r3)*t-trial)/8)
    u = 1-trial/4-alpha
    v = u*q-omega*(trial/4-z-5*t/16)
    assert q>0 and u>0 and v>0, (t,side,trial,float(q),float(u),float(v))
    print("interval",str(t),"L >=",side,"gap >",float(trial),
          "rounded z, q and final slack",float(z),float(q),float(v))


def pair_table():
    def data(n,m):
        c = lambda j: Q(j*(j+2),3)
        b = lambda j: 2*c(j)/(j+1)
        dist = [(Q(k+1,(n+1)*(m+1)),(c(n)+c(m)-c(k))/2)
                for k in range(m-n,n+m+1,2)]
        gamma = sum(p*abs(d) for p,d in dist)
        return b(n)*b(m)/2,gamma,dist
    choices = ((1,1),(1,2),(2,2),(2,3))
    helpers = {((1,1),(1,1)):('9/5','1/2','1/2','10/9'),
               ((1,1),(1,2)):('12/7','1/5','3/5','15/13'),
               ((1,2),(1,2)):('5/3','1/3','1/3','6/5')}
    values = []
    for a,b in combinations_with_replacement(choices,2):
        u,g,s = data(*a)
        v,h,w = data(*b)
        p,d = s[0]
        q,e = w[0]
        if (a,b) in helpers:
            weights = list(map(Q,helpers[(a,b)]))
            ind = [x*y for x,i in s for y,j in w]
            costs = [abs(i+j) for x,i in s for y,j in w]
            costs = [val*(3 if i==0 else Q(5,3)) for i,val in enumerate(costs)]
            candidate = []
            for x in (Q(0),min(p,q)):
                joint = [x,p-x,q-x,1+x-p-q]
                candidate.append(sum(k*(a*l+r/a)/2 for k,a,l,r in
                                     zip(costs,weights,ind,joint)))
            z = max(candidate)
        else:
            H = sum(x*y*abs(i+j) for x,i in s for y,j in w)
            eta = (d+e)*sqrt_ceil(p*q*min(p,q))
            z = (5*sqrt_ceil((g+h)*H)+4*eta)/3
        assert z<RHO*(u+v)
        values.append(z/(u+v))
    for u,v in ((3,3),(3,4)):
        l,g,_ = data(u,v)
        assert 5*(l-g)+l/5>16/(3*sqrt_floor(Q(3)))
    assert (5*(1-Q(25,48)*sqrt_ceil(Q(3)))+Q(1,5))*Q(128,25)>16/(3*sqrt_floor(Q(3)))
    assert max(values)<Q('1.603')
    print('10 two-edge checks, rounded largest ratio',float(max(values)))

def graph_data(a):
    xp = json.loads((REF/'X.json').read_text(encoding='utf8'))
    x = list(map(Q,('0','3.7','10.744','29.108','75.009')))
    assert xp['atoms']==[1,25,689,21890,740348]
    assert len(xp['upper'])==len(x)
    for val0,lim in zip(map(Q,xp['upper']),x):
        assert val0<=lim
    b = [Q(0),Q(1,12)]+[v/8 for v in a[2:]]
    y = [Q(0)]*9
    kappa = [Q(0)]*9
    positive = [Q(0)]*9
    for i,length in zip((2,4,6,8),(13,63,173,367)):
        data = load(i,REF)
        assert len(data)==length
        kappa[i] = sum(data.values())
        y[i] = upward(sum(map(abs,data.values()))/4)
        positive[i] = sum(max(Q(0),z) for z in data.values())
    for n in range(5,END+1):
        if n>8:
            y.append(upward(a[n]/6+conv(b,x,n)) if n%2==0 else Q(0))
        x.append(upward(RHO0*a[n]+RHO*conv(a,x,n)+2*conv(x,y,n)))
    return x,y,b,kappa,positive


def band_tail(a,x,y,b,t):
    m,p,_ = ground_bound(a,t)
    px,py = val(x,t),val(y,t)
    bb = t/12+(m-2*t)/8
    sx = (RHO0*(m-p)+RHO*(m*px-convolution_sum(a,x,t))
          +2*(px*py-convolution_sum(x,y,t)))
    sy = (m-p)/6+bb*px-convolution_sum(b,x,t)
    assert sx>=0 and sy>=0
    d = 1-RHO*m-2*py-2*px*bb-2*sy
    c = sx+2*px*sy
    assert d>0 and d*d>8*bb*c
    u = 2*c/(d+sqrt_floor(d*d-8*bb*c))
    v = sy+bb*u
    assert u>=sx+(RHO*m+2*py)*u+2*px*v+2*u*v
    assert v>=sy+bb*u
    q = RHO*m+2*(px+u)*bb+2*(py+v)
    assert q<1
    return px+u,py+v,4*(py+v-val(y[:9],t))/t**10,q,v


def main():
    pair_table()
    a = scalar_data()
    for s in ('0.25','0.3','0.301','0.3012','0.30121'):
        m,p,d = ground_bound(a,Q(s))
        if s=='0.3012':
            assert p<Q('0.95') and d>Q('0.0000418')
        if s=='0.30121':
            assert p<Q('0.95') and d>Q('0.0000248')
        print('t',s,'rounded p, discriminant, m',float(p),float(d),float(m))
    for t,L,g in [('.15',8,'3.80'),('.20',8,'3.21'),('.25',8,'2.295'),
                  ('.27',8,'1.827'),('.29',8,'1.134'),('.29',10,'1.212'),
                  ('.30',8,'.367'),('.30',16,'.649'),
                  ('.301',8,'.156'),('.301',26,'.477'),
                  ('.3012',8,'.051'),('.3012',58,'.370')]:
        gap_test(a,Q(t),L,Q(g))
    x,y,b,kappa,positive = graph_data(a)
    for i,cap in ((4,'.002404'),(6,'.014210'),(8,'.005352')):
        assert positive[i]<Q(cap)
    for j in (2,4,6,8):
        print('kappa',j,kappa[j], 'rounded',float(kappa[j]),
              'positive column mass',float(positive[j]))
    penalty = lambda t: sum(Q(i*i,16)*positive[i]*t**(i-2) for i in (4,6,8))
    assert penalty(Q('0.19'))<Q(1,112)
    for z,cap in [('.05',110000),('.10',130000),('.12',150000),('.15',200000),
                  ('.16',230000),('.17',270000),('.18',350000),('.19',550000)]:
        t = Q(z)
        xx,yy,C,q,v = band_tail(a,x,y,b,t)
        print("band",z,"rounded X, Y, C, q",float(xx),float(yy),float(C),float(q))
        assert C<cap
        if z=='.12':
            tail12 = v
        if z in ('.05','.10','.15'):
            mid = 4+val(kappa,t)
            err = cap*t**10
            print('outward bracket, units of 1e-14',
                  (mid-err)*10**14//1,ceil((mid+err)*10**14))
    t,r = Q('0.10'),Q('0.12')
    path = penalty(t)+sum(Q(i*i,4)*y[i]*t**(i-2) for i in range(10,END+1))
    path += Q((END+1)**2,4)*tail12*(t/r)**(END+1)/t**2
    assert Q((END+2)**2,(END+1)**2)*t/r<1 and path<Q('0.008896')<Q(1,112)
    print("uniform branch comparison",float(path),'< 1/112')
    print('All rational data and scalar bounds passed.')


if __name__=='__main__':
    main()
