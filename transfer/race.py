"""Can an ordinary notebook remember which earlier event to trust?

Each page is addressed by the *current complete* binary word. Competing
markers are races: which of two other words was seen more recently?
The two colors may be raw words, or groups induced by a candidate
pairing in the paid prefix. The learner is not told a tag, object,
delay, rewarded event, trial boundary, or what the race means.
"""
from itertools import combinations
from math import log
from random import Random

from graph_agent.revisit import _ties
from transfer.quotient import direction, pack


def races(words, raw, grouped):
    """Compete within a resolution. Admit no pairing without support."""
    keys = tuple(dict.fromkeys(words))
    levels = [tuple((x,) for x in keys)] if raw else []
    mask = direction(words) if grouped else None
    if mask is not None:
        blocks = {}
        for x in keys:
            key = min(pack(x),pack(x)^mask)
            blocks.setdefault(key,[]).append(x)
        levels.append(tuple(tuple(v) for v in blocks.values()))
    # Singleton pairs can overlap after an incomplete match.
    return mask,tuple(dict.fromkeys(pair for level in levels for pair in combinations(level,2)))


class Price:
    """Online log score under Jeffreys smoothing; working score for grades."""
    def __init__(self,n):
        self.n = [1.]*n
        self.pay = [.5]*n
        self.total = 1.
        self.gross = .5
        self.active = self.passive = 0.

    def observe(self,a,y):
        p,q = self.pay[a]/self.n[a],self.gross/self.total
        self.active += y*log(p)+(1-y)*log(1-p)
        self.passive += y*log(q)+(1-y)*log(1-q)
        self.n[a] += 1
        self.pay[a] += y
        self.total += 1
        self.gross += y

    def values(self):
        return [w/n for w,n in zip(self.pay,self.n,strict=True)]


class Page:
    """Fit from actions actually bought at this address, including failed ones."""
    def __init__(self,n,count):
        self.pooled = Price(n)
        self.rows = [(Price(n),Price(n)) for _ in range(count)]
        self.fee = log(max(1,count))
        self.best = None

    def learn(self,signs,a,pay):
        self.pooled.observe(a,pay)
        best,lead = None,self.fee
        for i,(bit,(u,v)) in enumerate(zip(signs,self.rows,strict=True)):
            (v if bit else u).observe(a,pay)
            gain = u.active+v.active-max(self.pooled.active,u.passive+v.passive)
            if gain > lead+1e-12:
                best,lead = i,gain
        self.best = best

    def quote(self,signs):
        if self.best is None:
            return self.pooled.values()
        return self.rows[self.best][signs[self.best]].values()


class Race:
    """One selected past distinction per current address, or no distinction."""
    raw, grouped = True, False

    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        self.k,self.v = n_actions,value_index
        self.rng = Random(seed)
        self.pending = self.mask = None
        self.pages,self.last = {},{}
        self.tick,self.pairs = 0,()
        self.prefix = []

    def read(self,key):
        if key not in self.pages:
            self.pages[key] = Page(self.k,len(self.pairs))
        def latest(group):
            return max(self.last.get(w,-1) for w in group)
        return self.pages[key], [latest(u)>latest(v) for u,v in self.pairs]

    def step(self,x):
        if self.pending is not None:
            raise RuntimeError("Outstanding command")
        key = tuple(x[:self.v])+tuple(x[self.v+1:])
        page,signs = self.read(key)
        self.selection = self.pairs[page.best] if page.best is not None else None
        ties = _ties(page.quote(signs))
        # Exogenous invitations and tie uniforms are matched across notebooks.
        draw,offer,u = self.rng.random(),self.rng.randrange(self.k),self.rng.random()
        a = offer if draw < .10 else ties[int(u*len(ties))]
        self.pending = key,page,signs,a
        return a

    def record(self,key,page,signs,a,pay):
        page.learn(signs,a,pay)
        self.last[key] = self.tick
        self.tick += 1

    def learn(self,y):
        if self.pending is None:
            raise RuntimeError("No choice")
        key,page,signs,a = self.pending
        self.pending = None
        self.record(key,page,signs,a,y[self.v])
        if self.prefix is None:
            return
        self.prefix.append((key,a,y[self.v]))
        if self.tick == 128:
            self.mask,self.pairs = races([w for w,_,_ in self.prefix],self.raw,self.grouped)
            self.pages,self.last,self.tick = {},{},0
            # Reindex only real choices. The fit, including the vocabulary
            # selected from these readings, is not independent evidence.
            for w,chosen,pay in self.prefix:
                self.record(w,*self.read(w),chosen,pay)
            self.prefix = None


class WideRace(Race):
    """Coarse events only; no fallback to raw markers after abstaining."""
    raw, grouped = False, True


class MixedRace(Race):
    """One contest across both vocabularies, not a vote of two policies."""
    raw, grouped = True, True
