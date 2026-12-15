"""A small regression stump, fitted on anonymously inferred joint exposures.

One present bit partitions an earlier quote's joint exposures. Within
each leaf use one signed reading, or fit its coefficient afresh. Search
all present conditions and all current or already nominated arguments.
Neither conditions nor readings nor the switching law are provided.
"""
from dataclasses import dataclass
from math import log

from transfer.contradiction import prediction
from transfer.joint import Term,describe
from transfer.reassign import Borrow,Search


@dataclass(frozen=True)
class Fork(Term):
    test:int
    low:tuple
    high:tuple

    def quote(self,x):
        if x[self.gate]!=self.polarity:
            return 0.
        if x[self.partner]!=self.sign:
            return self.price*x[self.column]
        i,p=self.high if x[self.test]>0 else self.low
        return p*x[i]


def stump(data,pair,width,fit):
    import numpy as np
    if len(pair)!=2 or any(not isinstance(q,Term) or not q.sign or not q.polarity for q in pair):
        return pair
    x,a,y=data
    rows=[prediction(q,x,a,len(y)) for q in pair]
    r=y-sum(row[-1] for row in rows)
    r-=r.mean()
    top,winner=0.,pair
    for j,q in enumerate(pair):
        at,u,actions,old=rows[j]
        if not at.any() or q.price==0.:
            continue
        # Removing the other price leaves the effective contribution
        # of this one, plus the unexplained part of the bill.
        words=u[at]
        target=r[at]+old[at]
        tests=sorted(set(range(width))-{q.gate,q.partner})
        ids=sorted(set(range(width))|{q.column,pair[1-j].column})
        if not tests:
            continue
        groups=words[:,tests]
        left=np.concatenate((groups<0,groups>0),axis=1).T.astype(float)
        signals=words[:,ids]*actions[at,None]
        cross=left@(signals*target[:,None])
        mass=left@(signals*signals)
        if fit:
            prices=cross/(1+mass)
            merit=prices*cross
        else:
            prices=np.where(cross>=0,abs(q.price),-abs(q.price))
            merit=2*prices*cross-prices*prices*mass
        best=merit.argmax(axis=1)
        values=merit[np.arange(len(best)),best]
        cuts=values.reshape(2,-1).sum(axis=0)
        present=(left.sum(axis=1)>0).reshape(2,-1).all(axis=0)
        if not present.any():
            continue
        k=int(np.where(present,cuts,-np.inf).argmax())
        old_value=float(target@target-r[at]@r[at])
        fee=log(2*len(tests)*(2*len(ids))**2)
        if fit:
            fee+=log(max(2,len(target)))
        gain=2*(float(cuts[k])-old_value)-fee
        if gain<=top:
            continue
        def leaf(index):
            slot=int(best[index])
            return ids[slot],float(prices[index,slot])
        new=Fork(q.strength,q.price,q.lag,q.column,q.gate,q.polarity,
                 q.partner,q.sign,q.price,tests[k],leaf(k),leaf(k+len(tests)))
        winner,top=((pair[0],new) if j else (new,pair[1])),gain
    return winner


class Split(Search):
    fit_leaf=False

    def fit(self):
        pair=super().fit()
        if len(self.rows)<=3*(self.horizon-1):
            return pair
        return stump(describe(self.rows,self.horizon),pair,self.width,self.fit_leaf)


class Slopes(Split):
    fit_leaf=True


class ForkPrice(Borrow):
    bank=Split

    def learn(self,y):
        super().learn(y)
        if self.steps%self.refresh==0:
            extra={i for q in self.links if isinstance(q,Fork)
                   for i in (q.test,q.low[0],q.high[0])}
            self.columns=tuple(sorted(set(self.columns)|extra))


class ForkFree(ForkPrice):
    bank=Slopes
