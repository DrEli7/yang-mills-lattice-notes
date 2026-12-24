"""Low-energy checks for hamiltonian.tex, with a rigorous one-plaquette example.

Run with Python 3.10 or newer. No external packages. Only the one-plaquette
calculation targets an actual spectrum here. It is not a 3D spatial lattice.
"""
import math
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product


def check(ok, context):
    if not ok:
        raise ArithmeticError(context)


def roots_below(cut, t, k, scale, last_shift):
    """Exact Sturm count for the first k+1 spins, evaluated at cut / scale.

    The character basis has diagonal 4 n(n+2)/3 and constant off-diagonal
    -t/2. The shift is subtracted only from the very last diagonal.
    """
    a, b, sign, changes = 0, 1, 1, 0
    off2 = (3 * t * scale)**2
    for n in range(k + 1):
        val = (8*n*(n+2)*scale-6*cut)*b - off2*a
        if n == k:
            val = val*last_shift.denominator - last_shift.numerator*6*scale*b
        if val:
            new_sign = 1 if val > 0 else -1
            changes += int(new_sign != sign)
            sign = new_sign
        a, b = b, val
    return changes


def eigen_interval(t, k, j, shift=F(0), scale=10**20):
    lower = -(t + 2 + math.ceil(shift))*scale
    # First two trial characters give a valid upper edge even with a negative shift.
    upper = (5+t)*scale
    while upper - lower > 1:
        mid = (upper+lower)//2
        if roots_below(mid, t, k, scale, shift) <= j:
            lower = mid
        else:
            upper = mid
    return F(lower,scale), F(upper,scale)


def one_face(t,k):
    """Certified enclosure for the untruncated SU(2) one-face gap.

    Eliminating the tail above k costs at most a negative boundary shift,
    since only the last basis vector couples out. Inertia below each z <= D
    is bracketed by those of the original and shifted finite matrices.
    """
    top = [eigen_interval(t,k,j)[1] for j in (0,1)]
    d = F(4*(k+1)*(k+3),3)-t
    check(top[1] < d, "tail separation")
    shift = F(t*t,4)/(d-top[1])
    bottom = [eigen_interval(t,k,j,shift)[0] for j in (0,1)]
    check(all(bottom[i] <= top[i] for i in (0,1)), "monotone boundary perturbation")
    return bottom[1]-top[0], top[1]-bottom[0]


def outward(x, places, lower):
    mult = 10**places
    z = (math.floor if lower else math.ceil)(x*mult)
    return f"{z//mult}.{z%mult:0{places}d}"


def verify_one_face():
    print("one-face character Hamiltonian (only), rigorous outward gap brackets")
    print(" t          K             lower                upper            coarse width")
    for t in (0,1,16,256,4096,65536):
        r=max(1, math.isqrt(math.isqrt(t)))
        small,large=one_face(t,4*r), one_face(t,8*r)
        check(small[0] <= large[1] and large[0] <= small[1], "intervals disagree")
        check(0 < large[0] <= large[1] and large[1]-large[0]<F(1,10**10), "bracket width")
        if t==0:
            check(large[0]<=4<=large[1],"electric normalization")
        print(f"{t:6d} {8*r:7d} {outward(large[0],12,True):>21} "
              f"{outward(large[1],12,False):>21} {float(small[1]-small[0]):12.3e}")


def step(x,i,L):
    return tuple((a+(i==j))%L for j,a in enumerate(x))


def boundary(x,i,j,L):
    return {(x,i),(x,j),(step(x,i,L),j),(step(x,j,L),i)}


def verify_geometry(L,ell):
    check(L%ell==0 and L//ell >=4 and ell>=3,"coarse drawing")
    volume = L**3
    I=set()
    children=[]
    for i in range(L-1):
        for y,z in product(range(L),repeat=2):
            if not (y or z):
                continue
            e=((i,y,z),0)
            I.add(e)
            parent=(i,y,z-1) if z else (i,y-1,0)
            children.append((e,boundary(parent,0,2 if z else 1,L)))
    check(len(I)==(L-1)*(L*L-1) and 4*len(I)>=3*volume,"forest size")
    done=set()
    for e,p in children:
        check((p & I) - done == {e},"nontriangular")
        done.add(e)
    coarse=set()
    interior=set()
    for origin in product(range(0,L,ell),repeat=3):
        for i in range(3):
            x=origin
            for d in range(ell):
                check((x,i) not in coarse,"coarse overlap")
                coarse.add((x,i))
                if 0<d<ell-1:
                    interior.add((x,i))
                x=step(x,i,L)
    check(len(coarse)==3*(L//ell)**3*ell,"edge count")
    for x in product(range(L),repeat=3):
        for i,j in combinations(range(3),2):
            check(len(interior & boundary(x,i,j,L))<=1, "conditional independence")
    print(f"L={L}, ell={ell}: {len(I)} forest links, {len(interior)} independent interior links")


def verify_spin_count():
    # Exact multiplicities from binary coupling and from pairwise trivalent vertices.
    def pair(i,j):
        return range(abs(i-j),i+j+1,2)
    for n in product(range(4),repeat=6):
        m=Counter({0:1})
        for j in n:
            tmp=Counter()
            for i,count in m.items():
                for k in pair(i,j): tmp[k]+=count
            m=tmp
        paired=sum(c in pair(a,b) for a,b,c in product(*(pair(n[i],n[i+1]) for i in (0,2,4))))
        check(m[0]==paired and m[0]**2<=math.prod(j+1 for j in n),"intertwiner")
    print("4096 six-valent multiplicities checked")
    for n in product(range(1,5), repeat=4):
        for shifts in product((-1,1),repeat=4):
            check(sum(shifts) in (-4,-2,0,2,4),"full grade")
            for size in (1,2,3,4):
                before=sum(n[:size]); after=before+sum(shifts[:size])
                z=lambda a: min(5,max(0,a-3))
                check(abs(z(before)-z(after))<=4,"clipped grade")
    print("grade shifts and clipping checked")


def verify_conjugation():
    # Finite symmetric band examples. The Rayleigh comparison uses the exact
    # double commutator, and the imaginary-conjugation bound uses row sums.
    for n in (11,19,73):
        for r in (1,2,3,5,9):
            edges=[(i,i+d,F(((i+4)*(d+1))%17-8,9))
                   for i in range(n) for d in (2,4) if i+d<n]
            f=[F((i*i+1)%17-8,13) for i in range(n)]
            z=[min(n//2,max(0,i-2)) for i in range(n)]
            m=4*r
            soft=[min(F(1),max(F(0),F(n-1-i,m))) for i in range(n)]
            lhs=rhs=F(0)
            rows=[0.0]*n
            ref=[0.0]*n
            for i,j,h in edges:
                a,b=soft[i],soft[j]
                lhs+=(2*a*b-a*a-b*b)*f[i]*h*f[j]
                rhs-=((a-b)**2)*h*f[i]*f[j]
                for ix in (i,j):
                    rows[ix]+=abs(float(h))*(math.cosh((z[i]-z[j])/(4*r))-1)
                    ref[ix]+=abs(float(h))
            check(lhs==rhs, "double commutator")
            check(max(rows)<=max(ref)*(math.cosh(1/r)-1)+1e-12,"conjugation by row sum")
    for r in (1,1.1,2,3,5,100):
        for k in (0,1,2,3,4):
            p=[math.cos(j*math.pi/4) for j in range(5)]
            z=math.cosh(1/(4*r))
            l=[math.prod((z-p[j])/(p[i]-p[j]) for j in range(5) if i!=j) for i in range(5)]
            check(abs(sum(l[j]*math.cos(k*j*math.pi/4) for j in range(5))-
                      math.cosh(k/(4*r)))<1e-12,"Chebyshev interpolation")
            check(abs(sum(abs(l[j]-(j==0)) for j in range(5))-(math.cosh(1/r)-1))<1e-12,
                  "shifted Chebyshev norm")
    print("band-matrix identities, clipping and Chebyshev tests passed")


def link_tail(r,q):
    """Exact product for integer r in the separate-link cutoff."""
    threshold = 18*r
    check(isinstance(r,int) and r>=1 and q>=threshold, "link threshold")
    return math.prod((F(10*r*r,10*r*r+n)**4 for n in range(threshold,q)),start=F(1))


def verify_local_cutoff():
    check(F(1,3)-F(16,100)>F(1,6), "local electric absorption")
    check(54>2*(23+F(5,2)) and F(5,2)**2>6, "window separation")
    check(2*(2*23+8)==108, "local min-max constant")
    for r in (1,2,3,8):
        threshold = 18*r
        for stop in (threshold,threshold+1,3*threshold):
            def error(n):
                if n<threshold or n>=stop:
                    return F(0)
                ratio = (1+F(n,10*r*r))**2
                return (ratio+1/ratio)/2-1
            for n in range(3*threshold+2):
                check(4*r**4*(error(n-1)+error(n))<=F(16*n*n,100), "block error")
        for q in (2*threshold,2*threshold+1,3*threshold):
            check(link_tail(r,q)<=(1+F(q,20*r*r))**(-2*(q-1)), "product estimate")
    # Include an arbitrary maximum on untouched links. Both endpoints of
    # every nonzero commutator block must lie in the same plaquette tail.
    for q,m in ((2,1),(2,2),(3,3)):
        soft = lambda n: min(m,max(0,q+m-n))
        for before in product(range(q+m+2),repeat=4):
            for shifts in product((-1,1),repeat=4):
                after = tuple(n+d for n,d in zip(before,shifts))
                if min(after)<0:
                    continue
                for rest in (0,q-1,q,q+1,q+m,q+m+1):
                    i,j=max(*before,rest),max(*after,rest)
                    check(abs(i-j)<=1 and abs(soft(i)-soft(j))<=1, "maximum grade")
                    if soft(i)!=soft(j):
                        check(max(before)>=q and max(after)>=q, "local tail support")
    r,N,q=2,648,51
    eta=link_tail(r,q)
    check(4*N*eta<=1 and q+r-1==52, "separate link cutoff")
    check(108*N*r*r*eta<F("2.90e-14"), "separate link error")
    print("separate link example K=52, exact gap error bound below 2.90e-14")


def constants():
    from math import cosh,exp,sqrt,pi,e,ceil
    check(1+sqrt(6)+4*(cosh(1)-1)<6, "electric weight")
    check(2*(1+20/16)/(1-2*exp(-4))<5, "soft error")
    check(7.5>2*(1+sqrt(6)), "magnetic weight")
    check(F(28,3)+16*sqrt(2/3)<23, "trial gap")
    check(12*sqrt(2/3)+3<=14, "Fisher bound")
    c0=sqrt(2/pi)*(2*e/3)**1.5*52**1.5
    check(2*e**3*c0/64**3<1/8, "small budget")
    N,r,s=648,2,40
    budget=ceil(6*N*r)+ceil(2*r*s)+ceil(4*r)+4
    err=5*N*r*r*exp(-s)
    check(budget==7948 and err<5.51e-14,"cutoff example")
    M,ell=648,16384
    eps=2*56**6*(15/14)**(6-(ell-2)/(2*r*r))
    a=40*M*eps*exp(23)
    check(M*eps<=.01 and eps<4.11e-51 and a<.5 and 2*ell*a<3.4e-32,"coarse example")
    print(f"electric example K={budget}, eigenvalue-error limit {err:.9g}")
    print(f"blocking example epsilon={eps:.9g}, a_D={a:.9g}, shift limit {2*ell*a:.9g}")


if __name__=="__main__":
    constants()
    for length,ell in ((12,3),(16,4),(24,4),(24,6),(48,12)):
        verify_geometry(length,ell)
    verify_spin_count()
    verify_conjugation()
    verify_local_cutoff()
    verify_one_face()
    print("Finite tests passed. They do not certify the analytic results or the Clay problem.")
