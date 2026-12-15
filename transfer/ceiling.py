"""Information ceiling under independent Exchange coin flips (not fixed seeds).

Two price hypotheses, equal prior, known possible pivot and labels, no
access to hidden payment coins. Derivation in the accompanying note.
Standard library only. No agent, world draw, or training.
"""
from fractions import Fraction as F
from itertools import product
from math import comb


def opening(rise):
    return ((46,50,4),(50,50,0)) if rise else ((54,42,4),(50,42,8))


BOTH=((46,54),(54,46))


def simulate(rise,early,x,y):
    """Generate any actual pair of one-bill laws from a stronger channel."""
    a=21 if rise else 25
    b=46-a
    p=50+a*x+b*y
    q=50+b*x+(b if early else a)*y
    if early:
        if x==0:
            return p,q,[F(p,100)]*3
        row=opening(rise)[0]
        z=p if x==1 else 100-p
        choices=[1,F(z-row[0],row[1]),0]
        return p,q,choices if x==1 else [1-v for v in choices]
    total=F(p+q,100)
    delta=F(q-p,8)
    return p,q,[(total+delta)/2,(total-delta)/2]


def verify_channels():
    for rise,early,x,y in product((0,1),(0,1),(-1,0,1),(-1,0,1)):
        rows=opening(rise) if early else BOTH
        p,q,f=simulate(rise,early,x,y)
        if not all(0<=z<=1 for z in f):
            raise ValueError("Invalid randomization")
        got=[sum(v*w for v,w in zip(row,f,strict=True)) for row in rows]
        if got!=[p,q]:
            raise ValueError("Wrong bill probabilities")


def first(n,rise):
    left,right=opening(rise)
    for i in range(n+1):
        for j in range(n-i+1):
            repeat=comb(n,i)*comb(n-i,j)
            yield tuple(repeat*a**i*b**j*c**(n-i-j) for a,b,c in (left,right))


def ceiling(t,rise):
    """Maximum equal-prior accuracy in the more informative experiment."""
    if type(t) is not int or t<0:
        raise ValueError("Nonnegative number of elapsed actions required")
    u=min(7,max(0,t-2))
    v=max(0,t-9)
    a=[comb(v,k)*46**k*54**(v-k) for k in range(v+1)]
    b=a[::-1]
    g=list(first(u,rise))
    total=100**(u+v)
    if any(sum(z)*sum(h)!=total for z,h in zip(zip(*g),[a,b],strict=True)):
        raise ValueError("Lost probability mass")
    overlap=sum(min(p*x,q*y) for p,q in g for x,y in zip(a,b,strict=True))
    return 1-F(overlap,2*total)


def earliest(percent,rise):
    if not 50<percent<100:
        raise ValueError("Need a target strictly between chance and perfection")
    lo,hi=0,1
    while 100*ceiling(hi,rise)<percent:
        lo,hi=hi,hi*2
    while hi-lo>1:
        mid=(hi+lo)//2
        if 100*ceiling(mid,rise)<percent:
            lo=mid
        else:
            hi=mid
    return hi


if __name__=="__main__":
    verify_channels()
    print("Elapsed, ceiling %: earlier contributor up / down")
    for t in (0,2,3,9,16,32,64,128,256,512):
        print(t,*(round(100*float(ceiling(t,r)),4) for r in (True,False)))
    print("Target %, minimum conceivable elapsed actions: up / down")
    for rate in (65,70,75,80,85,90,95):
        print(rate,*(earliest(rate,r) for r in (True,False)))
