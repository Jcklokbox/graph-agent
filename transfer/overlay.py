"""Revise only one leaf of a currently paid quote.

A single conditional exception to the already selected bid. The other
leaf stays at its fitted joint convention. Compare two scores on the
same exercises: squared loss or the log score of a bounded payment.
Neither receives conditions or labels. This is an in-sample comparison,
not model identification; the alternatives are conditional priors.
"""
from math import log

from transfer.contradiction import prediction
from transfer.forkprice import Fork,ForkPrice
from transfer.joint import Term,describe
from transfer.reassign import Search


def evidence(outcomes,current,deltas,log_score):
    import numpy as np
    if not log_score:
        return 2*deltas*(2*(outcomes-current)[:,None]-deltas)
    # Reserve half a count for an unobserved outcome. Do not claim
    # absolute impossibility from an estimated price at a boundary.
    eps=.5/(1+len(outcomes))
    p=current[:,None]
    old=np.clip(p,eps,1-eps)
    new=np.clip(p+deltas,eps,1-eps)
    y=outcomes[:,None]
    return y*np.log(new/old)+(1-y)*np.log((1-new)/(1-old))


def consider(data,pair,width,log_score,shortlist=None,budget_only=False,*,free_tests=False,free_ids=False):
    import numpy as np
    if len(pair)!=2 or any(not isinstance(q,Term) or not q.sign or not q.polarity for q in pair):
        return pair
    x,a,y=data
    rows=[prediction(q,x,a,len(y)) for q in pair]
    base=sum(row[-1] for row in rows)
    base+=(y-base).mean()
    top,winner=0.,pair
    for j,q in enumerate(pair):
        at,u,actions,old=rows[j]
        if not at.any() or q.price==0.:
            continue
        charged=set(range(width) if shortlist is None else shortlist)
        tests=sorted(charged-{q.gate,q.partner})
        if not tests:
            continue
        ids=sorted(charged|{q.column,pair[1-j].column})
        cost=log(8*len(tests)*len(ids))
        # Optional independent diagnostic readouts, never selected by
        # the live policy. They keep the old support check and fee.
        if budget_only or free_tests:
            tests=sorted(set(range(width))-{q.gate,q.partner})
        if budget_only or free_ids:
            ids=sorted(set(range(width))|{q.column,pair[1-j].column})
        words=u[at]
        gates=words[:,tests]
        mask=np.concatenate((gates<0,gates>0),axis=1).T.astype(float)
        signs=words[:,ids]*(q.price*actions[at,None])
        diff=np.concatenate((signs,-signs),axis=1)-old[at,None]
        gain=mask@evidence(y[at],base[at],diff,log_score)
        gain[mask.sum(axis=1)==len(words),:]=-np.inf
        i,k=map(int,np.unravel_index(gain.argmax(),gain.shape))
        score=float(gain[i,k])-cost
        if score<=top:
            continue
        ordinary=getattr(q,"alternative",q.column),q.together
        special=ids[k%len(ids)],q.price if k<len(ids) else -q.price
        low,high=(special,ordinary) if i<len(tests) else (ordinary,special)
        new=Fork(q.strength,q.price,q.lag,q.column,q.gate,q.polarity,
                 q.partner,q.sign,q.price,tests[i%len(tests)],low,high)
        top,winner=score,((pair[0],new) if j else (new,pair[1]))
    return winner


class ExceptionSearch(Search):
    log_score=False

    def fit(self):
        pair=super().fit()
        if len(self.rows)<=3*(self.horizon-1):
            return pair
        return consider(describe(self.rows,self.horizon),pair,self.width,self.log_score)


class LogSearch(ExceptionSearch):
    log_score=True


class Override(ForkPrice):
    bank=ExceptionSearch


class LogOverride(ForkPrice):
    bank=LogSearch
