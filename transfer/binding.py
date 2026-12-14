"""Should two query addresses share one recalled contrast and its prices?

Keep the marker alphabet fixed while changing the page used for a
query. All candidates are ordinary tables. No indicator of the paid
event, grouping, calendar or the direction of the teaching transfer.
"""
from math import log

from transfer.race import Page, WideRace
from transfer.quotient import pack


class JoinedRace(WideRace):
    """Always share the current page if the earlier geometry test permits it."""
    def index(self,key):
        n = pack(key)
        return n if self.mask is None else min(n,n^self.mask)

    def read(self,key):
        return super().read(self.index(key))


def evidence(page):
    """Prequential price support after the same search fee as for a single page."""
    if page.best is None:
        return page.pooled.active
    u,v = page.rows[page.best]
    return u.active+v.active-page.fee


class Binding:
    """One ordinary page or two. Pay the search penalty for each fitted marker."""
    def __init__(self,k,markers):
        self.n,self.count = k,markers
        self.common = Page(k,markers)
        self.own = {}

    def read(self,key):
        if key not in self.own:
            self.own[key] = Page(self.n,self.count)
        split = (len(self.own)>1 and
                 sum(map(evidence,self.own.values())) > evidence(self.common)+log(2))
        return self.own[key] if split else self.common

    def learn(self,key,signs,a,pay):
        self.common.learn(signs,a,pay)
        self.own[key].learn(signs,a,pay)


class BindingRace(JoinedRace):
    """Pool or separate entire current pages, not votes at each step."""
    market = Binding

    def read(self,key):
        i = self.index(key)
        if i not in self.pages:
            self.pages[i] = self.market(self.k,len(self.pairs))
        def latest(group):
            return max(self.last.get(w,-1) for w in group)
        pairs = [latest(u)>latest(v) for u,v in self.pairs]
        return self.pages[i].read(key),pairs

    def record(self,key,page,signs,a,pay):
        self.pages[self.index(key)].learn(key,signs,a,pay)
        self.last[key] = self.tick
        self.tick += 1


def command_support(page,index):
    """Prequential paid likelihood on one address, not on the wider market."""
    if index is None:
        return page.pooled.active
    u,v = page.rows[index]
    return u.active+v.active


class Dissent(Binding):
    """Transfer a contrast when it does not lose on the local command bills.

    Each page still has to pay the ordinary search penalty to propose
    a contrast. Compare both proposals on the SAME local history. If
    no local contrast qualified, or the evidence there is tied, borrow
    the common page including its prices; otherwise use local prices
    when the local comparison wins. No votes, no guessed second bill.
    """
    cost = 0.

    def read(self,key):
        if key not in self.own:
            self.own[key] = Page(self.n,self.count)
        local = self.own[key]
        if local.best is None:
            return self.common
        lead = command_support(local,local.best)-command_support(local,self.common.best)
        return local if lead>self.cost+1e-12 else self.common


class Toll(Dissent):
    """Control for requiring one bit of support beyond the marker search."""
    cost = log(2)


class DissentRace(BindingRace):
    market = Dissent


class TollRace(BindingRace):
    market = Toll
