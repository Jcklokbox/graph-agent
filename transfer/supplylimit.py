"""A stricter information ceiling when the offer windows are known.

P77's existing exogenous schedules, independent hidden Bernoulli
settlements. No use of their realized payments or actions. Verify a
candidate crossing table by two exact comparisons per schedule.
"""
from functools import cache
from fractions import Fraction
from itertools import accumulate,product
from math import comb
from statistics import fmean
import json
from pathlib import Path

from transfer.ceiling import first, verify_channels
from transfer.exchange import Exchange, PLAN


# Initial numerical search, NOT assumed valid. Columns: the early
# component rises / falls. Rows: short 0..5, long 0..5.
CROSSINGS=((175,194),(179,195),(146,169),(171,180),(182,194),(167,185),
           (169,188),(173,180),(155,181),(177,187),(164,174),(159,171))


def available(w,i):
    """Upper envelope: grant any physically controllable supply."""
    if i-2 in w.events:
        g=1
    elif w.stream[i-2][3][1]:
        g=w.stream[i-2][2][0]^(w.orientation<0)
    else:
        g=w.stream[i-1][2][1]
    return g,w.queue[i-2]


def schedule(area,i,parts):
    w=Exchange(PLAN["namespace"],area,i,"low","carry")
    a=PLAN["areas"].index(area)
    post=[j for j in w.events if j>=w.pivot]
    premium=[j for j in post if w.queue[j] and w.stream[j][0][0]!=w.targets[j]]
    def field(k,price="low",law="carry"):
        return parts[price][k][law]["clerk"][a][i]
    if len(w.events)!=field("stakes") or len(post)!=field("post_n"):
        raise ValueError("Wrong opening counts")
    for task in ("low","high"):
        for law in PLAN["laws"]:
            if field("no_n",task)+field("no_n",task,"trick")!=len(premium):
                raise ValueError("Wrong paired support")
            sign=w.sign*(-1 if law=="trick" else 1)
            for waiting,k in enumerate(("yes_n","no_n")):
                count=0
                for j in post:
                    s,_,p=w.stream[j][0]
                    t=w.targets[j]
                    if w.queue[j]==waiting and s!=t and sign*p!=(s if task=="low" else t):
                        count+=1
                if count!=field(k,task,law):
                    raise ValueError("Wrong sign or direction")
    return w,len(premium)


def groups(w,t):
    early=int(w.delays[0]!=2)
    m=f=s=b=0
    for j in range(2,t):
        x=available(w,w.pivot+j-2)[early]
        y=available(w,w.pivot+j-9)[1-early]
        if x and y:
            if j<9:
                m+=1
            else:
                b+=1
        elif x:
            f+=1
        elif y and j>=9:
            s+=1
    return m,f,s,b


@cache
def binary(n,p):
    return tuple(comb(n,i)*p**i*(100-p)**(n-i) for i in range(n+1))


def weighted_overlap(x,y,a,cum):
    """min(x*a[i],y*a[n-i]) summed at the exact likelihood crossing."""
    lo,hi=0,len(a)
    while lo<hi:
        k=(lo+hi)//2
        if x*a[k]>y*a[-1-k]:
            lo=k+1
        else:
            hi=k
    return y*cum[lo]+x*cum[len(a)-lo]


def limit(w,t,rise):
    m,f,s,b=groups(w,t)
    if not rise:
        f,s=s,f
    one=tuple(zip(binary(f,71),binary(f,75),strict=True))
    two=tuple(zip(binary(s,75),binary(s,71),strict=True))
    both=binary(b,46)
    tail=list(accumulate(reversed(both),initial=0))
    overlap=0
    for (l,r),(p,q) in product(first(m,rise),one):
        x,y=l*p,r*q
        if x and y:
            overlap+=sum(weighted_overlap(x*u,y*v,both,tail) for u,v in two)
    return 1-Fraction(overlap,2*100**(m+f+s+b))


def verify():
    verify_channels()
    parts=json.loads((Path(__file__).with_name("results")/"exchange-matched.json").read_bytes())["tasks"]
    dates=product(PLAN["areas"],PLAN["calendars"])
    count=0
    for (area,i),pair in zip(dates,CROSSINGS,strict=True):
        w,n=schedule(area,i,parts)
        count+=n
        for t,rise in zip(pair,(True,False),strict=True):
            if not limit(w,t-1,rise)<Fraction(4,5)<=limit(w,t,rise):
                raise ValueError("Incorrect crossing")
        print(area,i,"pivot",w.pivot,"questions",n,"80% ceilings first cross at",*pair)
    print("Matched questions:",count)
    for slots in zip(*CROSSINGS,strict=True):
        print(min(slots),fmean(slots),max(slots))


if __name__=="__main__":
    verify()
