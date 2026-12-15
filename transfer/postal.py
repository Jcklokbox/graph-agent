"""One binary policy for deferred quotes, event memory and future openings.

An isolated research alternative; not the project's default Agent.
Use the P60 physical-table and P52 menu operations directly. There is
no recognition of worlds and no supplied role for any observation.
"""
from collections import deque
from itertools import product
from random import Random

from transfer.dynamics import qualifier,reading,resolve,scope,tables
from transfer.station import Archive,Fixed,Raw,Station


def best(links,columns,known):
    """Expected value of choosing after reading a partially predicted word."""
    missing=tuple(i for i,v in enumerate(known) if v is None)
    if len(missing)>5:
        raise ValueError("At most two quotes with one optional replacement reading")
    bits=dict(zip(columns,known,strict=True))
    total=0.
    for signs in product((-1,1),repeat=len(missing)):
        for i,v in zip(missing,signs,strict=True):
            bits[columns[i]]=v
        total+=abs(sum(q.quote(bits) for q in links))
    return total/(1<<len(missing))


class Map:
    """One table per physical destination, with the P60 two-error correction."""
    degree=4

    def __init__(self,width,window):
        self.width=width
        self.frames=deque(maxlen=window)
        self.edges=()
        self.notes={}
        self.builder=None

    def answer(self,j,word):
        if j not in self.notes:
            return resolve(self.edges[j],word)
        tab,(term,ready)=self.notes[j]
        v=resolve(tab,word)
        if v is None:
            return None
        if term&word:
            return -v if ready else None
        return v if scope(term)&word else None

    def observe(self,x,a,y,refit):
        word=reading((*x,a))
        failures={}
        if self.edges:
            for j,actual in enumerate(y):
                v=self.answer(j,word)
                if v is not None and v!=actual:
                    failures[j]=self.notes.get(j,(self.edges[j],None))[0]
                elif v is None and j in self.notes:
                    root,(term,ready)=self.notes[j]
                    if not ready and term&word and resolve(root,word) is not None:
                        failures[j]=root
        self.frames.append((x,a,y))
        if refit:
            self.edges=(self.builder or tables)(self.frames,self.degree)
            self.notes={j:(base,note) for j,(base,_) in self.notes.items()
                        if (note:=qualifier(self.frames,base,j,2)) is not None}
        for j,base in failures.items():
            self.notes.pop(j,None)
            if note:=qualifier(self.frames,base,j,2):
                self.notes[j]=(base,note)

    def advance(self,x,a):
        word=reading((*x,a))
        return tuple(self.answer(j,word) for j in range(self.width))


class Postal:
    memory=Archive
    planning=True
    window=1024
    horizon=16
    refresh=128
    credit=.9
    bonus=.75

    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        if n_actions!=2:
            raise ValueError("Only binary commands")
        self.d=n_inputs-1
        self.v=value_index
        self.rng=Random(seed)
        self.ledger=Station(self.d,self.window,self.horizon)
        self.history=self.memory(self.d,self.horizon)
        self.map=Map(self.d,self.window)
        self.steps=0
        self.pending=None
        self.links=()
        self.columns=()
        self.cache={}

    def signals(self,x):
        return tuple(2*t-1 for t in (*x[:self.v],*x[self.v+1:]))

    def difference(self,a,b):
        # A future memory is unknown, not a promise to see the old
        # reading again. Unresolved inputs are priced as independent
        # fair signs. A limitation, not a learned belief about history.
        changed={i for i in self.columns if i<self.d and None not in (a[i],b[i]) and a[i]!=b[i]}
        if not changed:
            return 0.
        def value(x):
            key=tuple(x[i] if i in changed or i<self.d and a[i]==b[i] else None
                      for i in self.columns)
            if key not in self.cache:
                self.cache[key]=best(self.links,self.columns,key)
            return self.cache[key]
        return value(a)-value(b)

    def gain(self,bits):
        if not self.map.edges or not self.links:
            return 0.
        plus=minus=bits
        extra=0.
        for k in range(1,self.horizon+1):
            plus=self.map.advance(plus,1 if k==1 else None)
            minus=self.map.advance(minus,-1 if k==1 else None)
            if plus==minus:
                break
            extra+=self.difference(plus,minus)*self.credit**k/2
        return extra

    def step(self,x):
        if self.pending is not None:
            raise ValueError("Missing payment")
        bits=self.signals(x)
        address=self.history.address(bits)
        self.history.past.appendleft(bits)
        bid=sum(q.quote(address) for q in self.links)+self.gain(bits)
        mean=self.bonus*((bid>0)-(bid<0))
        action=int(2*self.rng.random()<1+mean)
        self.pending=bits,2*action-1,address,mean
        return action

    def learn(self,y):
        if self.pending is None:
            raise ValueError("Missing command")
        bits,a,address,mean=self.pending
        self.pending=None
        self.steps+=1
        refit=self.steps%self.refresh==0
        self.ledger.remember(address,a-mean,1-mean**2,y[self.v])
        if refit:
            self.links=self.ledger.fit()
            self.columns=tuple(sorted({q.column for q in self.links}|
                                      {q.gate for q in self.links if q.polarity}))
            self.cache.clear()
        if self.planning:
            self.map.observe(bits,a,self.signals(y),refit)


class Projection:
    def recorded(self,i):
        frame,j=divmod(i,self.d)
        if frame==1:
            return self.history.past[0][j]
        gate,bit=divmod(frame-2,2)
        return next((row[j] for row in self.history.past if row[gate]==2*bit-1),0)

    def next_price(self,a,b):
        # Same memory on both paths. Future physical readings must still
        # be known on both sides or contribute as unresolved fair signs.
        known=tuple(self.recorded(i) if i>=self.d else None for i in self.columns)
        def value(x):
            key=tuple(k if i>=self.d else x[i] if None not in (a[i],b[i]) else None
                      for k,i in zip(known,self.columns,strict=True))
            if key not in self.cache:
                self.cache[key]=best(self.links,self.columns,key)
            return self.cache[key]
        return value(a)-value(b)

    def gain(self,bits):
        if not self.map.edges or not self.links:
            return 0.
        plus=minus=bits
        extra=0.
        for k in range(1,self.horizon+1):
            plus=self.map.advance(plus,1 if k==1 else None)
            minus=self.map.advance(minus,-1 if k==1 else None)
            if plus==minus:
                break
            assess=self.next_price if k==1 else self.difference
            extra+=assess(plus,minus)*self.credit**k/2
        return extra


class Envelope(Postal):
    planning=False


class Clock(Postal):
    memory=Fixed


class Present(Postal):
    memory=Raw
