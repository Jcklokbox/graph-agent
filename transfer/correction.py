"""Use a newly contradicted physical prediction before collecting another fee.

One hypothesis under test, NOT a guarantee. A signed transfer wrong
on every activation of one extra literal, and correct everywhere
else, may need a local exception. The second reading is a physical
observation; it is not an unearned reward or a second action.
"""
from dataclasses import dataclass

from transfer.circuit import Rule,Window,infer
from transfer.forecast import Forecast
from transfer.lagbook import LagBook


@dataclass(frozen=True)
class Patch:
    base:Rule
    index:int
    sign:int
    invert:bool

    def predict(self,x,a=None):
        v=self.base.predict(x,a)
        if v is None or x[self.index] is None:
            return None
        if x[self.index]==self.sign:
            return -v if self.invert else None
        return v


def exception(rows,j,rule,minimum,invert):
    if isinstance(rule,Patch):
        rule=rule.base
    yes=[]
    no=[]
    for x,a,y in rows:
        v=rule.predict(x,a)
        if v is not None:
            (yes if v==y[j] else no).append(x)
    if len(yes)<16 or len(no)<minimum:
        return None
    candidates=[]
    for k,sign in enumerate(no[0]):
        if all(x[k]==sign for x in no) and all(x[k]!=sign for x in yes):
            candidates.append((k,sign))
    if len(candidates)!=1:
        return None
    k,sign=candidates[0]
    return Patch(rule,k,sign,invert)


class Revise(Forecast):
    """Revise only the contradicted edge; require exact separation."""
    minimum=1
    invert=True

    def read(self):
        old=self.edges
        super().read()
        if self.edges and old:
            self.repair(old,range(self.d))

    def repair(self,previous,targets):
        result=list(self.edges)
        for j in targets:
            if previous[j]:
                change=exception(self.frames,j,previous[j][0],self.minimum,self.invert)
                if change is not None:
                    result[j]=(change,)
        self.edges=tuple(result)

    def learn(self,y):
        surprise=[]
        previous=self.edges
        if previous and self.pending is not None:
            x,a=self.prev
            now=tuple(2*z-1 for z in (*y[:self.v],*y[self.v+1:]))
            for j,r in enumerate(previous):
                v=infer(r,x,a)
                if v is not None and v!=now[j]:
                    surprise.append(j)
        super().learn(y)
        if surprise and self.edges and self.steps%self.block:
            self.repair(previous,surprise)


class Wait(Revise):
    minimum=4


class Retreat(Revise):
    invert=False


class Horizon(Forecast):
    """Simple rival: predict the entire menu *directly* at each lag.

    Fit a command effect with up to two switches, as in Conditional.
    Also detect passive copies. No prediction uses another prediction.
    """
    depth=LagBook.horizon

    def read(self):
        LagBook.read(self)
        self.columns=tuple(sorted({q.column for q in self.links}|
                                  {q.gate for q in self.links if q.polarity}))
        self.prices={}
        self.edges=()
        if not self.columns or len(self.frames)<self.frames.maxlen:
            return
        layers=[]
        for lag in range(1,self.depth+1):
            tape=Window(self.frames,self.depth,lag)
            links={}
            for j in self.columns:
                rules=tape.links(j,True)
                if rules:
                    links[j]=rules
                else:
                    passive=[]
                    for k,bit in enumerate(tape.past):
                        miss=bit^tape.next[j]
                        if miss in (0,tape.full) and bit not in (0,tape.full):
                            passive.append(Rule(1 if miss==0 else -1,k,False,()))
                    if passive:
                        links[j]=tuple(passive)
            if any(edge.driven for group in links.values() for edge in group):
                layers.append((lag,links))
        self.edges=tuple(layers)

    def gain(self,bits):
        total=0.
        for lag,rules in self.edges:
            a=[None]*self.d
            b=[None]*self.d
            for j,r in rules.items():
                a[j]=infer(r,bits,1)
                b[j]=infer(r,bits,-1)
            total+=self.credit**lag*self.difference(a,b)/2
        return total
