"""Transfer one sign convention until a more local one earns its fee.

Given two already nominated questions, ask whether their changes of
direction also depend on the relative signs of their arguments. This
is a hand-provided enlargement of the interaction family; neither
these arguments nor any switch, delay, or sign is supplied. Physical
learning and action randomization stay unchanged.
"""
from dataclasses import dataclass
from itertools import product
from math import log

from transfer.coherent import LongList,Wide
from transfer.joint import Term,exposure,least,propose


@dataclass(frozen=True)
class RelativeTerm(Term):
    other:int
    negative:float

    def quote(self,x):
        if x[self.gate]!=self.polarity:
            return 0.
        amount=self.price
        if x[self.partner]==self.sign:
            r=x[self.column]*x[self.other]
            if r>0 or self.together==self.negative:
                amount=self.together
            elif r<0:
                amount=self.negative
        return amount*x[self.column]


UNCHANGED=(1,1)
SIGNS=tuple(product((1,-1),repeat=2))


def charge(p,q,pool):
    """Sharing one hypothesis saves a separate search only when enabled."""
    if pool:
        if p==q:
            return 0. if p==UNCHANGED else log(4)
        return log(16)
    return (int(p!=UNCHANGED)+int(q!=UNCHANGED))*log(4)


def select(data,links,pool):
    import numpy as np
    if len(links)!=2 or not all(x.polarity for x in links) or links[0].gate==links[1].gate:
        return propose(data,links,False)
    x,actions,cash=data
    n=len(cash)
    f=exposure(x,actions,n,links)
    common=x[:,links[0].column]*x[:,links[1].column]
    relations=np.stack([common[len(x)-n-q.lag:len(x)-q.lag] for q in links],axis=1)
    pos=f[:,2:]*(relations>0)
    neg=f[:,2:]*(relations<0)
    best=None
    for p,q in product(SIGNS,repeat=2):
        # If both require reversal, apply it even when one sign is
        # missing. If the directions disagree, abstain from correcting
        # that unresolved row. The same convention is used at issue.
        if p==q:
            transformed=f[:,:2]+f[:,2:]*[v-1 for v in p]
        else:
            transformed=f[:,:2]+pos*[v-1 for v in p]+neg*[v-1 for v in q]
            both=[int(i==j==-1)*-2 for i,j in zip(p,q,strict=True)]
            if any(both):
                transformed+=(f[:,2:]-pos-neg)*both
        score,prices=least(transformed,cash)
        score-=charge(p,q,pool)
        if best is None or score>best[0]:
            best=score,p,q,prices
    top,p,q,weights=best
    terms=[]
    for j,t in enumerate(links):
        other=links[1-j]
        price=float(weights[j])
        terms.append(RelativeTerm(t.strength,price,t.lag,t.column,t.gate,t.polarity,
                                  other.gate,other.polarity,p[j]*price,other.column,q[j]*price))
    return top,tuple(terms)


class ReviewScope(Wide):
    pool=True

    def assess(self,data,pair):
        return select(data,pair,self.pool)


class SeparateScope(ReviewScope):
    pool=False


class Scope(LongList):
    bank=ReviewScope


class PerCase(LongList):
    bank=SeparateScope
