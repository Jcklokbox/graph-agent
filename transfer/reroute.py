"""Challenge an occupied price using a candidate from the same learned role.

No new delayed slot and no unchosen payment. When a short revaluation
prefers another sign for the very same gate, lag and kind of memory,
keep the incumbent magnitude. Only the current cash component changes.
The physical forecast and short-task priority continue unchanged.
"""
from dataclasses import replace
from math import copysign

from transfer.retarget import Retarget


def substitute(old,options,width):
    def role(q):
        return q.lag,q.column//width,q.gate,q.polarity
    other=max((v for v in options if role(v)==role(old)),default=None,key=lambda v:v.strength)
    if other is None or (old.column==other.column and old.price*other.price>0):
        return None
    return replace(other,price=copysign(old.price,other.price))


class Reroute(Retarget):
    changes=()
    drop=False

    def price(self):
        selected=self.candidates(set())
        self.changes=tuple((q,v) for q in self.links if q.lag and
                           (v:=substitute(q,selected,self.d)) is not None)
        return self.select(selected,{q.lag for q in self.links})

    def alter(self,address,drop):
        total=0.
        for before,after in self.changes:
            old,new=before.quote(address),after.quote(address)
            if old*new<0:
                total+=(0. if drop else new)-old
        return total

    def deferred(self,address):
        return super().deferred(address)+self.alter(address,self.drop)


class Silence(Reroute):
    drop=True
