"""Choices can change a price on the NEXT VISIT. Never consult a task name.

A site remembers its own preceding command and the bills actually seen
when making each transition. All fixed-exploration variants get the
same random interventions, including on filler visits. Each consumes
one real action on each tick. No payout, role or delay hint.
"""
from random import Random
from math import sqrt

from graph_agent._bills import RenewingRow
from graph_agent.revisit import _ties


class Site:
    def __init__(self,n):
        self.arms = range(n)
        self.previous = None
        self.pooled = RenewingRow(n)
        self.rows = [RenewingRow(n) for _ in self.arms]

    def observe(self,a,pay):
        if self.previous is not None:
            self.rows[self.previous].visit(a,pay,.95)
        self.pooled.visit(a,pay,.95)
        self.previous = a

    def rates(self):
        """One unit of the ordinary price smooths a scarce transition."""
        ordinary = [self.pooled.rate(a) for a in self.arms]
        def price(row,a):
            s = row.survival[a]
            local = (row.wins[a]+ordinary[a]) / (row.trials[a]+1)
            return s*local + (1-s)*ordinary[a]
        return ordinary, [[price(row,a) for a in self.arms] for row in self.rows]

    def scores(self,depth):
        ordinary, matrix = self.rates()
        if depth == 0:
            return ordinary
        forecast = [0.]*len(self.arms)
        for _ in range(depth-1):
            forecast = [max(row[a]+.9*forecast[a] for a in self.arms) for row in matrix]
        immediate = ordinary if self.previous is None else matrix[self.previous]
        return [x+.9*v for x,v in zip(immediate,forecast,strict=True)]


class Here:
    """Local transition prices. Its current action is next visit's address."""
    depth = 1
    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        self.n,self.v = n_actions,value_index
        self.pages = {}
        self.pending = None
        self.rng = Random(seed)

    def step(self,x):
        if self.pending is not None:
            raise RuntimeError("Outstanding bill")
        key = tuple(x[:self.v])+tuple(x[self.v+1:])
        if key not in self.pages:
            self.pages[key] = Site(self.n)
        site = self.pages[key]
        self.quote = site.scores(self.depth)
        ties = _ties(self.quote)
        try_it,selection,tie = self.rng.random(),self.rng.randrange(self.n),self.rng.random()
        self.forced = try_it < .10
        action = selection if self.forced else ties[int(tie*len(ties))]
        self.pending = site,action
        return action

    def learn(self,y):
        if self.pending is None:
            raise RuntimeError("Missing command")
        site,a = self.pending
        site.observe(a,y[self.v])
        self.pending = None


class Flat(Here):
    """No transition information."""
    depth = 0


class There(Here):
    """One additional visit."""
    depth = 2


class Path(Here):
    """Twelve-visit forecast. Only the first action is bought."""
    depth = 12


class Options:
    """Strong short-program rival. Earn the price of pairs by *buying* both.

    No transition model. Each site chooses one of n² two-action
    programs, then buys its two commands on successive visits.
    The ordinary age bonus is in completed program opportunities.
    Interleaved sites have their own programs. Startup, mistakes and
    the final unfinished command still count towards the score.
    """
    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        self.n,self.v = n_actions,value_index
        self.pages = {}
        self.pending = None
        self.rng = Random(seed)

    def step(self,x):
        if self.pending is not None:
            raise RuntimeError("Outstanding bill")
        key = tuple(x[:self.v])+tuple(x[self.v+1:])
        if key not in self.pages:
            self.pages[key] = RenewingRow(self.n**2),None
        row,due = self.pages[key]
        if due is None:
            scores = [row.rate(a)+.04*sqrt(age) for a,age in enumerate(row.missed)]
            choices = _ties(scores)
            option = choices[0] if len(choices)==1 else self.rng.choice(choices)
            action = option//self.n
        else:
            option,_ = due
            action = option%self.n
        self.pending = key,option
        return action

    def learn(self,y):
        if self.pending is None:
            raise RuntimeError("Missing command")
        key,option = self.pending
        row,due = self.pages[key]
        if due is None:
            self.pages[key] = row,(option,y[self.v])
        else:
            row.visit(option,(due[1]+y[self.v])/2,.95)
            self.pages[key] = row,None
        self.pending = None
