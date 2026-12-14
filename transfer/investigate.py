"""Charge an investigation for buying the action that reaches it.

One possible improvement, not simultaneous improvements of all edges.
The same edge may occur twice in the next two visits. The learner
actually buys only the first action. No hidden labels, clock, or pulse.
"""
from math import sqrt

from graph_agent.revisit import _ties
from transfer.sequence import Here, Site


class Visit(Site):
    """Age at this address, not just when a transition is accessible."""
    def __init__(self,n):
        super().__init__(n)
        self.now = 0
        self.seen = [[0]*n for _ in self.arms]

    def observe(self,a,pay):
        self.now += 1
        if self.previous is not None:
            self.seen[self.previous][a] = self.now
        super().observe(a,pay)

    def quotes(self):
        """Two paid visits; charge at most one optimistic revision."""
        ordinary,prices = self.rates()
        p = self.previous
        if p is None:
            return {k:ordinary for k in ("plain","arm","edge","loop","reach")}
        def gain(value,age):
            return min(1.-value,.04*sqrt(age))
        bonus = [[gain(value,self.now-self.seen[i][a]) for a,value in enumerate(row)]
                 for i,row in enumerate(prices)]
        plain,arm,edge,loop,reach = [],[],[],[],[]
        for a in self.arms:
            nominal = [prices[p][a]+.9*x for x in prices[a]]
            upper = max(nominal)
            plain.append(upper)
            arm.append(upper+gain(prices[p][a],self.pooled.missed[a]))
            first = bonus[p][a]
            edge.append(upper+first)
            # A repeated edge gets the same revision on BOTH visits.
            repeated = nominal[a]+1.9*first if p==a else -1.
            loop.append(max(edge[-1],repeated))
            reach.append(max(loop[-1],max(x+.9*y for x,y in zip(nominal,bonus[a],strict=True))))
        return dict(plain=plain,arm=arm,edge=edge,loop=loop,reach=reach)


class ArmAge(Here):
    """Ordinary age bonus, same billing and forecasting as There."""
    kind = "arm"

    def step(self,x):
        if self.pending is not None:
            raise RuntimeError("Outstanding bill")
        key = tuple(x[:self.v])+tuple(x[self.v+1:])
        if key not in self.pages:
            self.pages[key] = Visit(self.n)
        site = self.pages[key]
        scores = site.quotes()
        # Same tie stream as There; NO invitation to random exploration.
        self.rng.random()
        self.rng.randrange(self.n)
        tie = self.rng.random()
        self.quote = scores[self.kind]
        ties = _ties(self.quote)
        a = ties[int(tie*len(ties))]
        self.deviates = {k:a not in _ties(v) for k,v in scores.items()}
        self.pending = site,a
        return a


class EdgeAge(ArmAge):
    """Try a currently available dormant transition."""
    kind = "edge"


class LoopAge(ArmAge):
    """Also count a dormant self-loop twice if purchased twice."""
    kind = "loop"


class ReachAge(ArmAge):
    """Also buy a command to reach a different dormant transition."""
    kind = "reach"
