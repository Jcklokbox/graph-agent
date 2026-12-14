"""Resolve conflicting interpolations, or keep a single local table.

Two hypotheses about transfer away from incomplete combinations.
Does a second value of the same input explain the other side? Can
one small subset account for the well-supported transitions instead
of retaining all minimal fragments?
"""
from itertools import combinations
from math import ceil,comb,log2

from transfer.fragments import Fragments,bits_of_evidence
from transfer.circuit import packed
from transfer.lagbook import LagBook


def complete(rules):
    # In a conflicting case prefer a literal whose *complement*
    # predicts the opposite answer. If two complete rules disagree,
    # still abstain. Preserve partial rules if no complete pair exists.
    ones={mask:v for mask,v in rules if mask.bit_count()==1}
    both=[]
    for mask,value in ones.items():
        other=1<<((mask.bit_length()-1)^1)
        if ones.get(other)==-value:
            both.append((mask,value))
    return tuple(both) or rules


class TwoSides(Fragments):
    def read(self):
        super().read()
        if self.steps%self.refresh==0 and self.edges:
            self.edges=tuple(map(complete,self.edges))


class ThreeSides(TwoSides):
    degree=3


def tables(frames,degree):
    """One best subset per output, by strongly supported coverage.

    Enumerate the same literal groups and use the same per-row screen.
    Keep every identified row of ONE table. Prefer smaller addresses
    on equal evidence, then first in input order (not invariant).
    """
    n=len(frames)
    source=packed((*x,a) for x,a,_ in frames)
    target=packed(y for x,a,y in frames)
    d=len(source)
    depth=min(d,degree)
    fee=ceil(log2(64*2*sum(comb(d,k)*2**k for k in range(1,depth+1))*len(target)))
    whole=(1<<n)-1
    columns=tuple((whole^x,x) for x in source)
    support=[0.]*len(target)
    best=[() for t in target]
    for k in range(1,depth+1):
        for subset in combinations(range(d),k):
            rows=[(whole,0)]
            for i in subset:
                rows=[(a&b,p|(1<<(2*i+v))) for a,p in rows for v,b in enumerate(columns[i])
                      if (a&b).bit_count()>=fee]
            scores={}
            table={}
            for group,address in rows:
                m=group.bit_count()
                for j,out in enumerate(target):
                    hits=(out&group).bit_count()
                    miss=min(hits,m-hits)
                    if (miss+1)*8>m+2:
                        continue
                    bits=bits_of_evidence(m,miss)
                    if bits<fee:
                        continue
                    scores[j]=scores.get(j,0.)+bits
                    table.setdefault(j,[]).append((address,1 if hits*2>m else -1))
            for j,value in scores.items():
                if value>support[j]:
                    support[j]=value
                    best[j]=tuple(table[j])
    return tuple(best)


class OneTable(Fragments):
    def read(self):
        LagBook.read(self)
        self.destinations=tuple((j,v) for j in range(self.d) if (v:=self.money(j)))
        if self.steps%self.refresh==0 and len(self.frames)>=self.refresh:
            self.edges=tables(self.frames,self.degree)


class ShortTable(OneTable):
    degree=3
