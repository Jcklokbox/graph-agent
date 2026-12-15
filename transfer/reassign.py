"""When two offers meet, one can use another reading instead of its own.

Compare the constant sign rules to *one* changed argument. A peer
argument or any present port may intervene, either polarity. Never
replace both arguments at once. Keep the pure-stage price amplitude.
This expresses a simple switch of source, not any Boolean function.
"""
from dataclasses import dataclass

from transfer.coherent import LongList,Wide,direction
from transfer.joint import Term,exposure


@dataclass(frozen=True)
class Transfer(Term):
    alternative:int

    def quote(self,x):
        if x[self.gate]!=self.polarity:
            return 0.
        if x[self.partner]==self.sign:
            return self.together*x[self.alternative]
        return self.price*x[self.column]


def race(candidates,other,cash):
    """Fit the same two-column centered ridge for a stack of alternatives."""
    import numpy as np
    a=candidates-candidates.mean(axis=0)
    b=other-other.mean()
    y=cash-cash.mean()
    aa=(a*a).sum(axis=0)+1.
    ab=b@a
    bb=b@b+1.
    d=aa*bb-ab*ab
    ay=y@a
    by=y@b
    left=(ay*bb-ab*by)/d
    right=(by*aa-ab*ay)/d
    return 2*(left*ay+right*by)-np.log(len(y)),left,right


def reassign(data,links,width,peer_only):
    from math import log
    import numpy as np

    top,values=direction(data,links)
    if len(links)!=2 or not all(q.polarity for q in links) or links[0].gate==links[1].gate:
        return top,values
    x,act,y=data
    f=exposure(x,act,len(y),links)
    for j,old in enumerate(links):
        other=links[1-j]
        ids={other.column}
        if not peer_only:
            ids.update(range(width))
        ids=sorted(ids-{old.column})
        if not ids:
            continue
        begin=len(x)-len(y)-old.lag
        part=slice(begin,len(x)-old.lag)
        u=x[part,:]
        on=(u[:,old.gate]==old.polarity)&(u[:,other.gate]==other.polarity)
        if not on.any():
            continue
        extra=(act[part]*on)[:,None]*u[:,ids]
        options=(f[:,j]-f[:,2+j])[:,None]+np.concatenate((extra,-extra),axis=1)
        scores,first,second=race(options,f[:,1-j],y)
        k=int(scores.argmax())
        score=float(scores[k])-log(4*(1 if peer_only else width+1))
        if score<=top:
            continue
        top=score
        new=ids[k%len(ids)]
        v=float(first[k])
        side=float(second[k])
        primary=Transfer(old.strength,v,old.lag,old.column,old.gate,old.polarity,
                         other.gate,other.polarity,v if k<len(ids) else -v,new)
        secondary=Term(other.strength,side,other.lag,other.column,other.gate,
                       other.polarity,old.gate,old.polarity,side)
        values=(secondary,primary) if j else (primary,secondary)
    return top,values


class Search(Wide):
    peer_only=False

    def assess(self,data,pair):
        return reassign(data,pair,self.width,self.peer_only)


class Peer(Search):
    peer_only=True


class Borrow(LongList):
    bank=Search

    def learn(self,y):
        super().learn(y)
        if self.steps%self.refresh==0:
            self.columns=tuple(sorted(set(self.columns)|
                                      {q.alternative for q in self.links if isinstance(q,Transfer)}))


class ExchangeOnly(Borrow):
    bank=Peer


class AtTill(Borrow):
    """Keep the fit and its current use; project the old argument."""
    def gain(self,bits):
        original=self.links
        self.links=tuple(Term(t.strength,t.price,t.lag,t.column,t.gate,t.polarity,
                              t.partner,t.sign,t.price) if isinstance(t,Transfer) else t
                         for t in original)
        try:
            return super().gain(bits)
        finally:
            self.links=original
