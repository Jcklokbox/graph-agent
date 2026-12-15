"""One coefficient per effect. Try all relative signs at coactivation.

A restricted alternative to four continuous coefficients. The two
terms may have any base prices, but only a sign, not a magnitude, may
change on a meeting. Pay a search cost over four patterns. Same
gate and delay discovery, retirement horizon and invoice alignment
as Joint unless the catalogue control is used.
"""
from collections import deque
from itertools import product
from math import log

from transfer.joint import Joint,Term,describe,exposure,least,propose
from transfer.station import Station


def key(links):
    return tuple(sorted((q.lag,q.column,q.gate,q.polarity) for q in links))


def direction(data,links):
    if len(links)!=2 or not all(x.polarity for x in links) or links[0].gate==links[1].gate:
        return propose(data,links,False)
    x,a,y=data
    f=exposure(x,a,len(y),links)
    top,prices=least(f[:,:2],y)
    signs=(1,1)
    for one,two in product((1,-1),repeat=2):
        if one==two==1:
            continue
        amplitude=f[:,:2]+f[:,2:]*[one-1,two-1]
        trial,weights=least(amplitude,y)
        if trial-log(4)>top:
            top,prices,signs=trial-log(4),weights,(one,two)
    terms=[]
    for j,q in enumerate(links):
        other=links[1-j]
        price=float(prices[j])
        terms.append(Term(q.strength,price,q.lag,q.column,q.gate,q.polarity,
                          other.gate,other.polarity,price*signs[j]))
    return top,tuple(terms)


class Review(Station):
    limit_past=1
    signed=True

    def __init__(self,*args):
        super().__init__(*args)
        self.old=deque(maxlen=self.limit_past)

    def assess(self,data,pair):
        return direction(data,pair) if self.signed else propose(data,pair,True)

    def fit(self):
        current=super().fit()
        if len(self.rows)<=3*(self.horizon-1):
            return current
        data=describe(self.rows,self.horizon)
        score,best=self.assess(data,current)
        seen={key(current)}
        for p in reversed(self.old):
            if key(p) in seen:
                continue
            seen.add(key(p))
            value,terms=self.assess(data,p)
            if value>max(0,score):
                score,best=value,terms
        self.old.append(best if len(best)==2 and score>0 else ())
        return best


class Wide(Review):
    limit_past=8


class Flexible(Wide):
    signed=False


class Coherent(Joint):
    bank=Review


class LongList(Joint):
    bank=Wide


class FlexibleList(Joint):
    bank=Flexible
