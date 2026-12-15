"""Look for a local contradiction, not a short memory of everything.

Keep Borrow's choice of menu and two fitted prices. Allow ONE revised
joint convention if the current forecast lost to the same rival on a
recent run of its own observed joint exposures. A centered, in-sample
excess-square score and a search fee, not an independent log likelihood.
No change to the issue-time gate, lag, or price on a single service.
"""
from math import log

from transfer.joint import Term,describe
from transfer.reassign import Borrow,Search,Transfer


def rewrite(q,column,sign):
    if q.column==column:
        return Term(q.strength,q.price,q.lag,q.column,q.gate,q.polarity,
                    q.partner,q.sign,sign*q.price)
    return Transfer(q.strength,q.price,q.lag,q.column,q.gate,q.polarity,
                    q.partner,q.sign,sign*q.price,column)


def prediction(q,x,a,n):
    import numpy as np
    idx=slice(len(x)-n-q.lag,len(x)-q.lag)
    s=x[idx]
    at=(s[:,q.gate]==q.polarity)
    both=(s[:,q.partner]==q.sign)&at
    base=at*q.price*s[:,q.column]
    new=q.together*s[:,getattr(q,"alternative",q.column)]
    return both,s,a[idx],np.where(both,new,base)*a[idx]


def local(data,pair,width,recent=None):
    import numpy as np
    if len(pair)!=2 or any(not isinstance(q,Term) or not q.sign or not q.polarity for q in pair):
        return pair
    x,a,y=data
    rows=[prediction(q,x,a,len(y)) for q in pair]
    predicted=sum(r[-1] for r in rows)
    error=y-predicted
    error-=error.mean()
    top,winner=0.,pair
    # The competitor can reverse the same reading, borrow a new one,
    # or restore the original reading, but cannot add a second port.
    for j,q in enumerate(pair):
        if isinstance(pair[1-j],Transfer):
            continue
        mask,u,actions,old=rows[j]
        if not mask.any() or q.price==0.:
            continue
        ids=sorted(set(range(width))|{q.column,pair[1-j].column})
        r=error[mask]
        trial=q.price*(actions[mask,None]*u[mask][:,ids])
        difference=np.concatenate((trial,-trial),axis=1)-old[mask,None]
        values=2*difference*(2*r[:,None]-difference)
        cost=log(4*(width+2))
        if recent is None:
            gains=values[::-1].cumsum(axis=0).max(axis=0)
            cost+=.5*log(len(values))
        else:
            gains=values[-recent:].sum(axis=0)
        k=int(gains.argmax())
        score=float(gains[k])-cost
        if score>top:
            new=rewrite(q,ids[k%len(ids)],1 if k<len(ids) else -1)
            top,winner=score,((pair[0],new) if j else (new,pair[1]))
    return winner


class Scan(Search):
    recent=None

    def fit(self):
        pair=super().fit()
        if len(self.rows)<=3*(self.horizon-1):
            return pair
        return local(describe(self.rows,self.horizon),pair,self.width,self.recent)


class Fixed(Scan):
    recent=32


class Amendment(Borrow):
    bank=Scan


class LastVotes(Borrow):
    bank=Fixed
