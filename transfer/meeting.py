"""Learn exceptions to a two-term quote at places where both apply.

At issue record the already nominated terms and the worker's own
propensity; do not ask which invoices actually paid. Accumulate signed
evidence only at the settlement age inferred for that term. A reversed
effect observed for one term when another is active is a local sign
change, not a redefinition of the price everywhere.
"""
from collections import OrderedDict,deque
from math import log

from transfer.prospect import Pocket


class Pair:
    """A local sign reversal inside both direct and projected prices."""
    __slots__=("base","other")

    def __init__(self,base,other):
        self.base=base
        self.other=other

    def quote(self,x):
        return -self.base.quote(x) if self.other.quote(x) else self.base.quote(x)


def signature(a,b):
    return (a.lag,a.column,a.gate,a.polarity,b.gate,b.polarity)


class Meet(Pocket):
    # At most eight ordered addresses of 128 paid offers each.
    accounts=8
    size=128
    forecast=True
    randomize=True

    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.due=deque([] for _ in range(self.horizon))
        self.pairs=OrderedDict()
        self.active=()

    def index(self):
        if len(self.links)!=2:
            return ()
        a,b=self.links
        if not a.polarity or not b.polarity or a.gate==b.gate:
            return ()
        return ((a,b),(b,a))

    def opposite(self,a,b):
        items=self.pairs.get(signature(a,b),())
        n=sum(x for x,w in items)
        w=sum(w for x,w in items)
        # Two terms, two signs. A screening cost, not a confidence level.
        return n*a.price<0 and 2*n*n>(1+w)*log(4)

    def gain(self,bits):
        if self.forecast:
            return super().gain(bits)
        current=self.links
        self.links=self.original
        try:
            return super().gain(bits)
        finally:
            self.links=current

    def step(self,x):
        pairs=self.index()
        flags=tuple(self.opposite(a,b) for a,b in pairs)
        if flags!=self.active:
            self.cache.clear()
            self.active=flags
        self.original=self.links
        if any(flags):
            self.links=tuple(Pair(a,b) if yes else a
                             for (a,b),yes in zip(pairs,flags,strict=True))
        try:
            out=super().step(x)
        finally:
            self.links=self.original
        _,action,address,mean=self.pending
        u,w=(action-mean,1-mean**2) if self.randomize else (action,1.)
        for a,b in pairs:
            if a.quote(address) and b.quote(address):
                self.due[a.lag].append((signature(a,b),u*address[a.column],w))
        return out

    def learn(self,y):
        super().learn(y)
        for k,v,w in self.due.popleft():
            slot=self.pairs.setdefault(k,deque(maxlen=self.size))
            slot.append((v*(y[self.v]-.5),w))
            self.pairs.move_to_end(k)
            if len(self.pairs)>self.accounts:
                self.pairs.popitem(last=False)
        self.due.append([])


class CashOnly(Meet):
    """Allow the exception for current payment but not for planning."""
    forecast=False


class DirectMeet(Meet):
    """Use the issued command, not its unexpected part."""
    randomize=False
