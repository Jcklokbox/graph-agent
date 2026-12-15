"""Counterfactual: a split quote may only be used in a known relation.

Use *identical* nominations, coefficients and menu comparison. A split
amendment is withheld when the two readings have never co-occurred in
this relative polarity in the retained paid rows. A single example is
enough. No changes to exploration or physical forecasting.
"""
from transfer.joint import Joint,describe
from transfer.coherent import Wide


class Restricted:
    def __init__(self,term,other,known):
        self.term=term
        self.known=known
        self.other=other

    def __getattr__(self,k):
        # Avoid an uninitialized fallback during copy.
        if k=="term":
            raise AttributeError(k)
        return getattr(self.term,k)

    def quote(self,x):
        t=self.term
        if t.polarity and x[t.gate]!=t.polarity:
            return 0.
        if x[t.column]*x[self.other.column] in self.known:
            return t.quote(x)
        return t.price*x[t.column]


def restrict(bank,terms):
    import numpy as np
    from transfer.joint import Term
    if len(terms)!=2 or not all(isinstance(q,Term) and q.polarity for q in terms):
        return terms
    a,b=terms
    if a.gate==b.gate:
        return terms
    x,_,_=describe(bank.rows,bank.horizon)
    both=(x[:,a.gate]==a.polarity)&(x[:,b.gate]==b.polarity)
    seen=tuple(map(int,np.unique(x[both,a.column]*x[both,b.column])))
    return Restricted(a,b,seen),Restricted(b,a,seen)


class Familiar(Wide):
    def fit(self):
        return restrict(self,super().fit())


class LocalPrice(Joint):
    bank=Familiar
