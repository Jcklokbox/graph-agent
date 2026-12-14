"""Learn which physical changes can be purchased, then price them.

A target bit may be a signed copy of an earlier bit, or a signed
product of the command and a bit (constant included). Do not depend
on a supplied sensor role. Use only exact recent links: this is not
expected to tolerate imperfect actuators.
"""
from collections import deque
from typing import NamedTuple

from transfer.lagbook import LagBook


class Trail(NamedTuple):
    length:int
    sign:int
    source:int|None

    def value(self,bits):
        return self.sign*(1 if self.source is None else bits[self.source])


def pathways(records,k,depth):
    """Exact sign-product paths into each final sensor, or None.

    k consecutive transitions per candidate. depth=1 uses a one-step
    model and follows passive copies backwards. depth>1 looks only
    for direct matches at each lag, without tracing a learned graph.
    """
    if len(records)<k+depth-1:
        return ()
    width=len(records[0][0])
    def packed(seq):
        return sum((x>0)<<i for i,x in enumerate(seq))
    def columns(bits):
        return tuple(packed(col) for col in zip(*bits,strict=True))
    full=(1<<k)-1
    past,actions,after=zip(*records,strict=True)
    targets=columns(after[-k:])
    choices={}
    def offer(key,entry):
        if key in (0,full):
            return
        # Ambiguous histories do not license a unique mechanism.
        choices[key]=entry if key not in choices else None
    for lag in range(1,depth+1):
        end=len(records)-lag+1
        sensors=columns(past[end-k:end])
        commands=packed(actions[end-k:end])
        for sign,mask in ((1,0),(-1,full)):
            offer(commands^mask,Trail(lag,sign,None))
            for j,bits in enumerate(sensors):
                # Positive product is a match, i.e. logical NOT XOR.
                offer(full^commands^bits^mask,Trail(lag,sign,j))
                if depth==1:
                    offer(bits^mask,Trail(0,sign,j))

    def trace(j):
        seen=set()
        sign=1
        while j not in seen:
            seen.add(j)
            edge=choices.get(targets[j])
            if edge is None:
                return None
            sign*=edge.sign
            if edge.length:
                return Trail(len(seen)-1+edge.length,sign,edge.source)
            j=edge.source
        return None

    return tuple(trace(j) for j in range(width))


class AllBids(LagBook):
    max_bids=LagBook.horizon


class Wake(LagBook):
    """Continuation via a learned chain of exact copies, one price per endpoint."""
    depth=1
    credit=.9

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.frames=deque(maxlen=self.block+self.depth-1)
        self.extra=()
        self.paths=()
        self.prev=None

    def step(self,x):
        action=super().step(x)
        self.prev=self.pending[0][:self.d],2*action-1
        return action

    def learn(self,y):
        if self.pending is not None:
            after=tuple(2*z-1 for z in (*y[:self.v],*y[self.v+1:]))
            self.frames.append((*self.prev,after))
        super().learn(y)

    def money(self,j):
        # Same surrounding words, one bit flipped. A next action
        # can choose either sign: value is abs(price difference / 2).
        def best(x,sign):
            bits=(*x[:j],sign,*x[j+1:])
            return abs(sum(t.quote(bits) for t in self.links))
        sample=list(self.frames)[-self.block:]
        return sum(best(x,1)-best(x,-1) for x,_,_ in sample)/(2*len(sample))

    def read(self):
        super().read()
        self.paths=pathways(self.frames,self.block,self.depth)
        self.extra=tuple((path,self.money(j)*self.credit**path.length)
                         for j,path in enumerate(self.paths) if path is not None)

    def bid(self,bits):
        return super().bid(bits)+sum(path.value(bits)*price for path,price in self.extra)


class Shortcut(Wake):
    """No traversal: directly remember the earlier command and sensor."""
    depth=LagBook.horizon


class OnlyNext(Wake):
    """Drop passive links during valuation, holding the estimator fixed."""
    def read(self):
        super().read()
        self.extra=tuple((path,price) for path,price in self.extra if path.length==1)


class Voucher(Wake):
    """Even simpler: pretend that qualifying gates never compete."""
    def money(self,j):
        return sum(abs(t.price)*t.polarity/2 for t in self.links if t.gate==j)
