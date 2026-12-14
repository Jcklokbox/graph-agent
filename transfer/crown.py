"""Can different commands fill the same role on two sides of a learned cue?

A role is inferred only from bills already seen at that observation.
It is not a semantic action, an instruction for a new cue, or a claim
that winning on average identifies the action that prepares tomorrow.
"""
from math import sqrt

from transfer.carry import matrix
from transfer.sequence import Site
from transfer.stamp import Stamp
from transfer.weave import Account


def groups(rows,ordinal=False):
    """Return two injective command → role maps, or abstain."""
    labels=[]
    tops=[]
    for row in rows:
        prices=row.values()
        arms=range(len(prices))
        ranking=sorted(arms,key=lambda i:-prices[i])
        top=ranking[0]
        if (len(prices)<2 or row.n[top]<=1 or
                prices[top]<=prices[ranking[1]]+1e-12):
            return None
        tops.append(top)
        if ordinal:
            # Ties below the unique first place follow command order.
            labels.append(tuple(ranking.index(i) for i in arms))
        else:
            labels.append(tuple(len(prices) if i==top else i for i in arms))
    return tuple(labels) if tops[0]!=tops[1] else None


class RoleAccount(Account):
    """One price table across the two sides, addressed by role at purchase."""
    ordinal=False
    retain=False
    future=True

    def __init__(self,n,count):
        super().__init__(n,count)
        self.mapping=None
        self.roles=None

    def observe(self,signs,a,pay,connected):
        super().observe(signs,a,pay,connected)
        index=self.trial.best
        identity=None if index is None else groups(self.trial.rows[index],self.ordinal)
        if identity is None:
            self.mapping=self.roles=None
            return
        if (index,identity)!=self.mapping:
            # Re-index actual purchases before quoting on a new partition.
            self.mapping=index,identity
            self.roles=Site(self.n+int(not self.ordinal))
            for bits,_,chosen,value in self.history:
                role=identity[(bits>>index)&1][chosen]
                self.roles.observe(role,value)
        else:
            self.roles.observe(identity[signs[index]][a],pay)

    def quote(self,signs,connected,forecast):
        if self.mapping is None:
            return super().quote(signs,connected,forecast)
        index,identity=self.mapping
        side=int(signs[index])
        ages=self.slots[side].pooled.missed
        ordinary,prices=self.roles.rates()
        if self.retain:
            prices=matrix(self.roles,ordinary)
        prev=self.roles.previous
        current=prices[prev] if prev is not None and self.future else ordinary
        counts=[row.total-.5 for row in self.trial.rows[index]]
        def best(role):
            if not self.future:
                return 0.
            # The top on the other side might be a different physical
            # command. Do not offer unreachable labels in either state.
            return sum(c*max(prices[role][r] for r in reachable)
                       for c,reachable in zip(counts,identity,strict=True))/sum(counts)
        return [min(1.,current[r]+.04*sqrt(age))+.9*best(r)
                for r,age in zip(identity[side],ages,strict=True)]


class OrdinalAccount(RoleAccount):
    ordinal=True


class HeldRole(RoleAccount):
    retain=True


class HeldOrdinal(OrdinalAccount):
    retain=True


class SingleRole(RoleAccount):
    future=False


class Crown(Stamp):
    factory=RoleAccount

    def step(self,x):
        a=super().step(x)
        page=self.pages[self.pending[0]]
        self.role_active=page.ledger[page.origin].mapping is not None
        return a


class Ordinal(Crown):
    factory=OrdinalAccount


class CrownHold(Crown):
    factory=HeldRole


class OrdinalHold(Crown):
    factory=HeldOrdinal


class SingleCrown(Crown):
    """Same default when the role is absent; ordinary prices when present."""
    factory=SingleRole
