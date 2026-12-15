"""Resolve conflicting interpolations, or keep a single local table.

Two hypotheses about transfer away from incomplete combinations.
Does a second value of the same input explain the other side? Can
one small subset account for the well-supported transitions instead
of retaining all minimal fragments?
"""
from transfer.dynamics import tables
from transfer.fragments import Fragments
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


class OneTable(Fragments):
    def read(self):
        LagBook.read(self)
        self.destinations=tuple((j,v) for j in range(self.d) if (v:=self.money(j)))
        if self.steps%self.refresh==0 and len(self.frames)>=self.refresh:
            self.edges=tables(self.frames,self.degree)


class ShortTable(OneTable):
    degree=3
