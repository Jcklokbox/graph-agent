"""A competing explanation for an apparent effect of our commands.

Predict the bill before it arrives. When a simple external clock
better explains paid bills, don't buy a costly change of future state.
No clock, period, direction, role, intervention or cost is provided.
"""
from math import log, sqrt

from graph_agent._bills import RenewingRow
from graph_agent.revisit import _evidence, _ties
from transfer.investigate import Visit
from transfer.sequence import Here


def offer(prices,ages):
    return [min(1.,x+.04*sqrt(age)) for x,age in zip(prices,ages,strict=True)]


def choose(rng,scores):
    rng.random()
    rng.randrange(len(scores[0]))
    tie=rng.random()
    def pick(values):
        xs=_ties(values)
        return xs[int(tie*len(xs))]
    return [pick(lst) for lst in scores]


class PlainAge(Here):
    """Immediate prices only, ordinary command age, no transition rows."""
    def step(self,x):
        if self.pending is not None:
            raise RuntimeError("Outstanding bill")
        key=tuple(x[:self.v])+tuple(x[self.v+1:])
        if key not in self.pages:
            self.pages[key]=RenewingRow(self.n)
        row=self.pages[key]
        quote=offer([row.rate(a) for a in range(self.n)],row.missed)
        a,=choose(self.rng,[quote])
        self.pending=row,a
        return a

    def learn(self,y):
        if self.pending is None:
            raise RuntimeError("No action")
        row,a=self.pending
        row.visit(a,y[self.v],.95)
        self.pending=None


class Clocks(Visit):
    """Each counter advances on visits to *this* sensory address."""
    periods=range(2,7)

    def __init__(self,n):
        super().__init__(n)
        self.rows_by_period=[[RenewingRow(n) for _ in range(k)] for k in self.periods]
        self.leads=[0.]*len(self.periods)

    def alternative(self):
        ordinary,matrix=self.rates()
        self.current=ordinary if self.previous is None else matrix[self.previous]
        self.heads=[rows[self.now%k] for rows,k in zip(self.rows_by_period,self.periods,strict=True)]
        def read(row,a):
            s=row.survival[a]
            local=(row.wins[a]+ordinary[a])/(row.trials[a]+1)
            return s*local+(1.-s)*ordinary[a]
        self.forecasts=[[read(row,a) for a in self.arms] for row in self.heads]
        best=max(range(len(self.leads)),key=self.leads.__getitem__)
        if self.leads[best] <= log(len(self.leads)):
            return None
        return offer(self.forecasts[best],self.pooled.missed)

    def observe(self,a,pay):
        # Use the PAST resolution estimate for both quotations.
        base=_evidence(self.current[a],pay)
        for i,row in enumerate(self.heads):
            delta=log(_evidence(self.forecasts[i][a],pay)/base)/self.pooled.strength
            self.leads[i]=.95*self.leads[i]+delta
            row.visit(a,pay,.95)
        super().observe(a,pay)


class WeatherArm(Here):
    """Clock veto on top of the ordinary two-visit offer."""
    kind="arm"
    observe_clocks=True

    def step(self,x):
        if self.pending is not None:
            raise RuntimeError("Outstanding bill")
        key=tuple(x[:self.v])+tuple(x[self.v+1:])
        if key not in self.pages:
            self.pages[key]=Clocks(self.n)
        site=self.pages[key]
        ordinary=site.quotes()[self.kind]
        other=site.alternative()
        self.uses_clock=other is not None
        a,b=choose(self.rng,[ordinary,other if self.uses_clock else ordinary])
        self.changed=a!=b
        self.pending=site,b
        return b


class WeatherEdge(WeatherArm):
    """Clock veto with checks of dormant transitions under the live model."""
    kind="edge"
