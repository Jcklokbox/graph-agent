"""Evaluate two possible future menus, not two prices in isolation.

Both commands change a future reading. What matters is the best offer
then, including whatever other opportunities are present. Unresolved
price inputs are provisionally treated as independent fair signs; this
may be a poor model. No search over future action sequences.
"""
from itertools import product

from transfer.circuit import infer
from transfer.counted import Counted
from transfer.lagbook import LagBook


def best(links,columns,known):
    """Expected value of choosing after reading a partially predicted word."""
    missing=tuple(i for i,v in enumerate(known) if v is None)
    if len(missing)>4:
        raise ValueError("Only the two-quote dictionary is supported")
    bits=dict(zip(columns,known,strict=True))
    total=0.
    for signs in product((-1,1),repeat=len(missing)):
        for i,v in zip(missing,signs,strict=True):
            bits[columns[i]]=v
        total+=abs(sum(q.quote(bits) for q in links))
    return total/(1<<len(missing))


class Forecast(Counted):
    """Propagate price-relevant coordinates under each possible action."""
    ambient=True

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.columns=()
        self.prices={}

    def read(self):
        LagBook.read(self)
        self.columns=tuple(sorted({q.column for q in self.links}|
                                  {q.gate for q in self.links if q.polarity}))
        self.prices={}
        self.edges=()
        if self.columns and len(self.frames)>=self.window:
            from transfer.counted import Counts
            w=Counts(self.frames,1,1)
            self.edges=tuple(w.best(j) for j in range(self.d))

    def difference(self,a,b):
        changed=[i for i in self.columns if None not in (a[i],b[i]) and a[i]==-b[i]]
        if not changed:
            return 0.
        def value(r):
            key=tuple(r[i] if (i in changed or self.ambient and a[i]==b[i]) else None
                      for i in self.columns)
            if key not in self.prices:
                self.prices[key]=best(self.links,self.columns,key)
            return self.prices[key]
        return value(a)-value(b)

    def gain(self,bits):
        if not self.edges:
            return 0.
        plus=minus=bits
        extra=0.
        for lag in range(1,self.look+1):
            plus=tuple(infer(r,plus,1 if lag==1 else None) for r in self.edges)
            minus=tuple(infer(r,minus,-1 if lag==1 else None) for r in self.edges)
            if plus==minus:
                break
            extra+=self.difference(plus,minus)*self.credit**lag/2
        return extra

    def bid(self,bits):
        return LagBook.bid(self,bits)+self.gain(bits)


class Average(Forecast):
    """Price only the consequences that change between actions."""
    ambient=False
