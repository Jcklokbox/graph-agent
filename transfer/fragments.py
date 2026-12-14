"""Acquire local consequences without a signed-product transition dictionary.

The primitive is a conjunction of at most four observed literals,
including the action if useful. A conclusion may be a positive or a
negative bit. Rules with a known shorter explanation are not added.
The bill dictionary and binary interface remain restricted.
"""
from functools import lru_cache
from itertools import combinations
from math import ceil,comb,log2

from transfer.circuit import Circuit,packed
from transfer.counted import Counted
from transfer.lagbook import LagBook


@lru_cache(maxsize=4096)
def bits_of_evidence(n,miss):
    # Against a fair coin. Not a certificate under biased selection.
    tail=sum(comb(n,r) for r in range(miss+1))
    return n-log2(tail)


def fits(frames,degree):
    n=len(frames)
    source=packed((*x,a) for x,a,_ in frames)
    target=packed(y for x,a,y in frames)
    d=len(source)
    depth=min(d,degree)
    masks=sum(comb(d,k)*2**k for k in range(1,depth+1))
    fee=ceil(log2(64*2*masks*len(target)))
    rules=[[] for t in target]
    whole=(1<<n)-1
    columns=tuple((whole^x,x) for x in source)
    # Each literal has a distinct bit. A full case fits a pattern iff
    # all its literal bits are present. Sensor and command enter alike.
    for k in range(1,depth+1):
        for subset in combinations(range(d),k):
            rows=[(whole,0)]
            for j in subset:
                rows=[(a&b,p|(1<<(2*j+v))) for a,p in rows for v,b in enumerate(columns[j])
                      if (a&b).bit_count()>=fee]
            for group,pattern in rows:
                m=group.bit_count()
                for j,target_bits in enumerate(target):
                    hits=(target_bits&group).bit_count()
                    miss=min(hits,m-hits)
                    # Both frequency and search penalties must clear.
                    if (miss+1)*8>m+2 or bits_of_evidence(m,miss)<fee:
                        continue
                    if any(s&pattern==s for s,v in rules[j]):
                        continue
                    rules[j].append((pattern,1 if hits*2>m else -1))
    return tuple(tuple(group) for group in rules)


def reading(x):
    return sum(1<<(2*i+(s>0)) for i,s in enumerate(x) if s is not None)


def predict(rules,observed):
    v=None
    for mask,sign in rules:
        if mask&observed==mask:
            if v is not None and v!=sign:
                return None
            v=sign
    return v


class Fragments(Circuit):
    """Partial predictions of the results of both commands; unknown is not zero."""
    degree=4
    window=1024
    refresh=128

    def read(self):
        LagBook.read(self)
        self.destinations=tuple((j,v) for j in range(self.d) if (v:=self.money(j)))
        if self.steps%self.refresh==0 and len(self.frames)>=self.refresh:
            self.edges=fits(self.frames,self.degree)

    def walk(self,bits):
        if not self.edges:
            return {}
        plus=minus=bits
        outcomes={}
        for lag in range(1,self.look+1):
            a=reading((*plus,1 if lag==1 else None))
            b=reading((*minus,-1 if lag==1 else None))
            plus=tuple(predict(q,a) for q in self.edges)
            minus=tuple(predict(q,b) for q in self.edges)
            if plus==minus:
                break
            for j,_ in self.destinations:
                if plus[j] is not None and minus[j]==-plus[j]:
                    outcomes.setdefault(j,plus[j]*self.credit**lag)
        return outcomes


class SmallFragments(Fragments):
    degree=3


class FlatFragments(Fragments):
    look=1


class DeepCounts(Counted):
    """Same 1,024 records and refresh schedule, single signed rule."""
    window=Fragments.window
    refresh=Fragments.refresh

    def read(self):
        if self.steps%self.refresh==0 and len(self.frames)>=self.refresh:
            from transfer.counted import Counts
            w=Counts(self.frames,1,1)
            self.edges=tuple(w.best(j) for j in range(self.d))
        LagBook.read(self)
        self.destinations=tuple((j,v) for j in range(self.d) if (v:=self.money(j)))

    def walk(self,bits):
        return super().walk(bits) if self.edges else {}
