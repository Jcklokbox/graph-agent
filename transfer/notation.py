"""Transfer a temporal question, NOT an answer.

Each page keeps its own action prices. Related addresses can propose
the same temporal contrast, even if the lucrative command on one side
would be a costly command on the other. As with Race, no hint about
a tag, signal, legal program or payoff map enters step or learn.
"""
from copy import copy

from transfer.binding import BindingRace, command_support
from transfer.race import Page


class Markers:
    """Fit one contrast across distinct pages with independent prices."""
    dissent = False

    def __init__(self,k,markers):
        self.n,self.count = k,markers
        self.own = {}
        self.scores = [0.]*markers
        self.fits = {}
        self.best = None

    def read(self,key):
        if key not in self.own:
            self.own[key] = Page(self.n,self.count)
            self.fits[key] = [0.]*self.count
        page = self.own[key]
        if self.best is None or self.dissent and page.best is not None and (
                command_support(page,page.best) > command_support(page,self.best)+1e-12):
            return page
        # A borrowed index must never overwrite which contrast the
        # receiving page would have selected from its own history.
        proposal = copy(page)
        proposal.best = self.best
        return proposal

    def learn(self,key,signs,a,pay):
        page = self.own[key]
        page.learn(signs,a,pay)
        incumbent = page.pooled.active
        previous = self.fits[key]
        self.best,lead = None,page.fee
        for i,(u,v) in enumerate(page.rows):
            gain = u.active+v.active-max(incumbent,u.passive+v.passive)
            self.scores[i] += gain-previous[i]
            previous[i] = gain
            if self.scores[i] > lead+1e-12:
                self.best,lead = i,self.scores[i]


class Rewrite(Markers):
    """An eligible local contrast can reject a shared reading of the past."""
    dissent = True


class MarkRace(BindingRace):
    market = Markers


class RewriteRace(BindingRace):
    market = Rewrite
