"""One ledger, two different questions about its address.

A recency contrast may predict the price to pay TODAY. It need not
decide which purchase changes TOMORROW. Preserve transitions across
prices; model the unknown next sign by its observed frequency. This
is an explicit simplifying assumption, not a learned transition law.
"""
from collections import deque
from itertools import combinations
from math import sqrt
from random import Random

from graph_agent.revisit import _ties
from transfer.race import Page
from transfer.sequence import Site


class Account:
    """Materialize only the winning marker's transaction book."""
    page=Page

    def __init__(self,n,count):
        self.n=n
        self.trial=self.page(n,count)
        self.plain=Site(n)
        self.history=deque(maxlen=128)
        self.slots=()

    def book(self,record,index,connected):
        signs,p,a,pay=record
        site=self.slots[(signs>>index)&1]
        if connected:
            site.previous=p
        site.observe(a,pay)

    def observe(self,signs,a,pay,connected):
        prior=self.trial.best
        self.trial.learn(signs,a,pay)
        packed=sum(int(b)<<i for i,b in enumerate(signs))
        record=(packed,self.plain.previous,a,pay)
        self.history.append(record)
        self.plain.observe(a,pay)
        winner=self.trial.best
        if winner is None:
            self.slots=()
        elif winner!=prior:
            self.slots=(Site(self.n),Site(self.n))
            for old in self.history:
                self.book(old,winner,connected)
        else:
            self.book(record,winner,connected)

    def quote(self,signs,connected,forecast):
        winner=self.trial.best
        if winner is None:
            cases,prob,now=(self.plain,),(1.,),0
        else:
            cases=self.slots
            now=int(signs[winner])
            counts=[row.total-.5 for row in self.trial.rows[winner]]
            prob=[x/sum(counts) for x in counts]
        selected=cases[now]
        previous=self.plain.previous if connected else selected.previous
        prices=[case.rates() for case in cases]
        ordinary,matrix=prices[now]
        bill=ordinary if previous is None else matrix[previous]
        ages=selected.pooled.missed
        today=[min(1.,x+.04*sqrt(age)) for x,age in zip(bill,ages,strict=True)]
        if not forecast:
            return today
        def next_visit(a):
            if not connected:
                return max(matrix[a])
            return sum(w*max(rows[a]) for w,(_,rows) in zip(prob,prices,strict=True))
        return [x+.9*next_visit(a) for a,x in enumerate(today)]


class Weave:
    """No event names, mode indicator, idle action or free interventions."""
    connected=forecast=True

    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        self.k,self.v=n_actions,value_index
        self.rng=Random(seed)
        self.tick=0
        self.last,self.pages={},{}
        self.pairs=()
        self.prefix=[]
        self.pending=None

    def signs(self,key):
        def newer(u,v):
            # A previous visit to the current key starts at the
            # boundary, as in the earlier anchor contrast.
            return self.last.get(u,-1 if u==key else -2)>self.last.get(v,-1 if v==key else -2)
        return [newer(x,y) for x,y in self.pairs]

    def account(self,key):
        if key not in self.pages:
            self.pages[key]=Account(self.k,len(self.pairs))
        return self.pages[key]

    def step(self,x):
        if self.pending is not None:
            raise RuntimeError("Outstanding purchase")
        key=tuple(x[:self.v])+tuple(x[self.v+1:])
        here=self.account(key)
        signs=self.signs(key)
        which=here.trial.best
        self.selected=None if which is None else self.pairs[which]
        self.quote=here.quote(signs,self.connected,self.forecast)
        choices=_ties(self.quote)
        # Coupled tie stream with the earlier notebooks.
        self.rng.random()
        self.rng.randrange(self.k)
        a=choices[int(self.rng.random()*len(choices))]
        self.pending=key,a,signs
        return a

    def record(self,key,a,pay,signs):
        self.account(key).observe(signs,a,pay,self.connected)
        self.last[key]=self.tick
        self.tick+=1

    def learn(self,y):
        if self.pending is None:
            raise RuntimeError("Missing command")
        key,a,signs=self.pending
        self.pending=None
        pay=y[self.v]
        self.record(key,a,pay,signs)
        if self.prefix is not None:
            self.prefix.append((key,a,pay))
            if self.tick==128:
                # Bound the event alphabet. This does not bound
                # the total number of distinct current addresses.
                alphabet=tuple(self.pages)[:16]
                self.pairs=tuple(combinations(alphabet,2))
                self.tick,self.last,self.pages=0,{},{}
                for key,a,pay in self.prefix:
                    self.record(key,a,pay,self.signs(key))
                self.prefix=None


class SeparateVisits(Weave):
    """A marker separates entire visits, including the last command."""
    connected=False


class NoFuture(Weave):
    """Forecast current prices but no consequence for the next visit."""
    forecast=False
