"""Which outgoing edge carries a payment for the last command here?

No numerical delay, frame ID, phase or opportunity is supplied. A
candidate event must have occurred on *every* completed trip to date.
A trip is just the interval between two identical raw observations.
"""
from collections import deque
from itertools import combinations
from math import log
from random import Random

from graph_agent.revisit import _ties
from transfer.weave import Account


def lead(page):
    """Evidence for a command vs no commands on the same paid outcomes.

    A marker pays its own search cost. These are prequential selection
    scores, not probabilities that an action caused a bill.
    """
    anchor=page.pooled
    strength=anchor.active-anchor.passive
    if page.best is None:
        return strength
    u,v=page.rows[page.best]
    return max(strength,u.active+v.active-max(anchor.passive,u.passive+v.passive)-page.fee)


class Letter:
    def __init__(self,k,columns,factory=Account):
        self.factory=factory
        self.k,self.columns=k,columns
        self.ledger={None:self.factory(k,columns)}
        self.closed=0
        self.due=None
        self.origin=None

    def first(self,choices):
        self.ledger.update((w,self.factory(self.k,self.columns)) for w in choices if w is not None)

    def settle(self,choices,bits,a):
        for w in tuple(self.ledger):
            if w not in choices:
                del self.ledger[w]
            else:
                self.ledger[w].observe(bits,a,choices[w],True)

    def close(self,middle,allow):
        if self.due is None:
            return
        a,price,bits=self.due
        self.due=None
        choices={None:price}
        if allow:
            for word,bill in middle:
                choices.setdefault(word,bill)
        if not self.closed:
            self.first(choices)
        self.settle(choices,bits,a)
        self.closed+=1
        self.origin=None
        best=max(0.,lead(self.ledger[None].trial))+log(len(self.ledger))
        for w,account in self.ledger.items():
            evidence=lead(account.trial)
            if evidence>best+1e-12:
                self.origin,best=w,evidence


class Stamp:
    """A single departure command can have different arrival and payoff addresses."""
    factory=Account
    delayed=True
    earliest=True
    horizon=64
    letter=Letter

    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        self.k,self.v=n_actions,value_index
        self.rng=Random(seed)
        self.pending=None
        self.prefix=[]
        self.pairs=()
        self.reset()

    def reset(self):
        self.now=0
        self.trail=deque(maxlen=self.horizon)
        self.pages={}
        self.last={}

    def interval(self,key):
        d=self.now-self.last.get(key,-self.horizon-1)
        return list(self.trail)[1-d:] if 1<d<=self.horizon else []

    def open(self,key):
        if key not in self.pages:
            self.pages[key]=self.letter(self.k,(1+self.earliest)*len(self.pairs),self.factory)
        page=self.pages[key]
        middle=self.interval(key)
        page.close(middle,self.delayed)
        def latest(u):
            return self.last.get(u,-1 if u==key else -2)
        signs=[latest(u)>latest(v) for u,v in self.pairs]
        if self.earliest:
            order={}
            for i,(word,_) in enumerate(middle):
                order.setdefault(word,i)
            # Only change an order if the trip itself supplies both operands.
            signs.extend(order[u]<order[v] if u in order and v in order else signs[i]
                         for i,(u,v) in enumerate(self.pairs))
        return page,signs

    def step(self,x):
        if self.pending is not None:
            raise RuntimeError("Two actions at one tick")
        key=tuple(x[:self.v])+tuple(x[self.v+1:])
        page,bits=self.open(key)
        entry=page.ledger[page.origin]
        self.billing=page.origin
        j=entry.trial.best
        self.comparison=None if j is None else ("first" if j>=len(self.pairs) else "last")
        self.selected=self.pairs[j%len(self.pairs)] if j is not None else None
        self.quote=entry.quote(bits,True,True)
        choices=_ties(self.quote)
        self.rng.random()
        self.rng.randrange(self.k)
        a=choices[int(self.rng.random()*len(choices))]
        self.pending=key,a,bits
        return a

    def record(self,key,a,x,signs):
        self.pages[key].due=(a,x,signs)
        self.trail.append((key,x))
        self.last[key]=self.now
        self.now+=1

    def learn(self,y):
        if self.pending is None:
            raise RuntimeError("No action")
        key,a,signs=self.pending
        self.pending=None
        price=y[self.v]
        self.record(key,a,price,signs)
        if self.prefix is not None:
            self.prefix.append((key,a,price))
            if self.now==128:
                self.pairs=tuple(combinations(tuple(self.pages)[:16],2))
                self.reset()
                for key,a,x in self.prefix:
                    self.record(key,a,x,self.open(key)[1])
                self.prefix=None


class NoSlip(Stamp):
    """Local bill only."""
    delayed=False


class NoEarly(Stamp):
    """Global recency only."""
    earliest=False
