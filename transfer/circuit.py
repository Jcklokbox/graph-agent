"""Conditionally available links and a strong direct-association control.

All links are fitted from a moving window. A switch is an observed
input sign, not an extra cue delivered by the evaluator. No exact
link through uncertain evidence or unobserved combinations is learned.
At decision time a walk can *compose* local links on a new input.
"""
from collections import deque
from dataclasses import dataclass
from itertools import combinations

from transfer.lagbook import LagBook
from transfer.wake import Voucher


@dataclass(frozen=True)
class Rule:
    sign:int
    source:int|None
    driven:bool
    switches:tuple

    def predict(self,x,a=None):
        if ((self.driven and a is None) or
                any(x[i]!=s for i,s in self.switches)):
            return None
        v=1 if self.source is None else x[self.source]
        if v is not None:
            return self.sign*v*(a if self.driven else 1)
        return None


def infer(rules,x,a=None):
    answer=None
    for edge in rules:
        pred=edge.predict(x,a)
        if pred is None:
            continue
        if answer is not None and pred!=answer:
            return None
        answer=pred
    return answer


def packed(rows):
    return tuple(sum((x==1)<<j for j,x in enumerate(bits)) for bits in zip(*rows,strict=True))


class Window:
    """Binary exact matches, with a minimum number of paid observations."""
    def __init__(self,rows,depth,lag):
        old,cmd,new=zip(*rows,strict=True)
        size=len(rows)-depth+1
        stop=len(rows)-lag+1
        self.past=packed(old[stop-size:stop])
        self.choices=packed((a,) for a in cmd[stop-size:stop])[0]
        self.next=packed(new[-size:])
        self.width=len(self.past)
        self.full=(1<<size)-1
        self.minimum=max(16,size//8)
        self.single=tuple((bit if s>0 else self.full^bit,((j,s),))
                          for j,bit in enumerate(self.past) for s in (-1,1))
        self.pairs=None

    def masks(self,d):
        if d==0:
            return ((self.full,()),)
        if d==1:
            return self.single
        if self.pairs is None:
            self.pairs=tuple((a&b,c+e) for (a,c),(b,e) in combinations(self.single,2)
                             if c[0][0]!=e[0][0] and (a&b).bit_count()>=self.minimum)
        return self.pairs

    def links(self,j,direct=False):
        """Use mirrors and gated products. Abstain on unidentified aliases."""
        result=[]
        seen=self.next[j]
        recipes=[(self.choices,None,True)]
        for i,p in enumerate(self.past):
            recipes.append((self.full^p^self.choices,i,True))
            if not direct:
                recipes.append((p,i,False))
        for d in range(3 if direct else 2):
            for mask,switches in self.masks(d):
                if mask.bit_count()<self.minimum:
                    continue
                if seen&mask in (0,mask) or self.choices&mask in (0,mask):
                    continue
                matches=[]
                for bits,i,driven in recipes:
                    if i is not None and self.past[i]&mask in (0,mask):
                        continue
                    diff=(bits^seen)&mask
                    if diff==0 or diff==mask:
                        matches.append(Rule(1 if diff==0 else -1,i,driven,switches))
                if len(matches)==1:
                    result.append(matches[0])
            if d==0 and result:
                break
        return tuple(result)


class Circuit(Voucher):
    """Compose predicted transitions until the effect disappears or repeats."""
    depth=1
    window=128
    direct=False
    connect=True
    look=16

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.frames=deque(maxlen=self.window+self.depth-1)
        self.edges=self.destinations=()
        self.shortcuts={}

    def read(self):
        # Deliberately use the same bill accounts and exploration as before.
        LagBook.read(self)
        if len(self.frames)<self.frames.maxlen:
            return
        prices=[self.money(j) for j in range(self.d)]
        self.destinations=tuple((j,v) for j,v in enumerate(prices) if v)
        self.shortcuts={}
        if not self.destinations:
            self.edges=()
            return
        if self.connect:
            tape=Window(self.frames,self.depth,1)
            self.edges=tuple(tape.links(j) for j in range(self.d))
        if self.direct:
            for lag in range(1,self.depth+1):
                tape=Window(self.frames,self.depth,lag)
                for j,_ in self.destinations:
                    rules=tape.links(j,True)
                    if rules:
                        self.shortcuts.setdefault(j,[]).append((lag,rules))

    def walk(self,bits):
        plus=minus=bits
        outcomes={}
        for lag in range(1,self.look+1):
            plus=tuple(infer(r,plus,1 if lag==1 else None) for r in self.edges)
            minus=tuple(infer(r,minus,-1 if lag==1 else None) for r in self.edges)
            if plus==minus:
                break
            for j,_ in self.destinations:
                if plus[j]==-1 and minus[j]==1:
                    outcomes.setdefault(j,-self.credit**lag)
                if plus[j]==1 and minus[j]==-1:
                    outcomes.setdefault(j,self.credit**lag)
        return outcomes

    def bids(self,bits):
        if not self.destinations:
            return {}
        outcomes=self.walk(bits) if self.connect else {}
        for j,candidates in self.shortcuts.items():
            for lag,rules in candidates:
                response=infer(rules,bits,1)
                if response is not None:
                    outcomes[j]=response*self.credit**lag
                    break
        return {j:price*outcomes[j] for j,price in self.destinations if j in outcomes}

    def bid(self,bits):
        return LagBook.bid(self,bits)+sum(self.bids(bits).values())


class Neighbor(Circuit):
    look=1


class Conditional(Circuit):
    """Direct lagged command products gated by zero, one, or two observed bits."""
    connect=False
    direct=True
    depth=16


class Reconciled(Circuit):
    """Prefer a directly observed link when available; otherwise compose."""
    direct=True
    depth=16
