"""What makes an immediate purchase transferable between readings?

Two small controls share exactly the same price and exploration rule.
Tender is a diagnostic: can a pooled sensory price and a local return
account compete on the same paid actions without a regime label?
"""
from random import Random

from graph_agent.revisit import _Views, _ties
from graph_agent.routes import suffix
from transfer.cells import MutualFresh
from transfer.reprice import Renewed


class Immediate:
    """One direct renewal ledger per full reading. No remembered trip."""
    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        self.v, self.k = value_index, n_actions
        self.rng = Random(seed)
        self.rows = {}
        self.pending = None

    def address(self,x):
        return tuple(x[:self.v])+tuple(x[self.v+1:])

    def step(self,x):
        if self.pending is not None:
            raise RuntimeError("Outstanding action")
        key = self.address(x)
        if key not in self.rows:
            self.rows[key] = Renewed(self.k)
        row = self.rows[key]
        options = _ties(row.scores())
        move = self.rng.choice(options) if len(options)>1 else options[0]
        self.pending = row, move
        return move

    def learn(self,y):
        if self.pending is None:
            raise RuntimeError("No outstanding action")
        row, move = self.pending
        row.observe(move,y[self.v])
        self.pending = None


class Pool(Immediate):
    """Same direct ledger, ignore the entire display."""
    def address(self,x):
        return ()


def earned(value, active, passive):
    """Prequential squared-error saving over the corresponding non-action account."""
    return (value-passive)**2 - (value-active)**2


class Tender(MutualFresh):
    """Compete on payment prediction, not who happened to collect more money.

    Each key has two prices (departure, later) and a direct sensory quote.
    Do not give credit for a lucrative context alone. Store predictions
    before payment and assess only the previous chosen action on return.
    This diagnostic can select the wrong explanation on a short history.
    """
    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        super().__init__(n_inputs,n_actions,value_index,seed)
        self.views = _Views(n_inputs-1,n_actions)
        self.old = {}
        self.gains = {}
        self.chosen = [0,0,0]

    def step(self,x):
        if self.pending is not None:
            raise RuntimeError("Outstanding action")
        raw = tuple(x[:self.v])+tuple(x[self.v+1:])
        direct, extra, _ = self.views.read(raw,.04)
        key,_ = self.read(raw)
        path = suffix(self.trail,key)
        gain = self.gains.setdefault(key,[0.,0.,0.])
        previous = self.old.get(key)
        if path and previous is not None:
            now,later = self.prices(path)
            for i,(p,q,y) in enumerate(zip(*previous,(now,now,later),strict=True)):
                gain[i] += earned(y,p,q)
        current = [a+b for a,b in zip(direct,extra,strict=True)]
        winner = 0
        if path:
            # The local estimates saw the same actions. Both use a
            # passive estimate from the *same* grouping, not a global null.
            rows = [self.pages[key,i].selected for i in (0,1)]
            ledger = self.pages[key,0].ledgers
            passive = .5+sum(w.all.total for w in ledger)/(1+sum(w.all.t for w in ledger))
            winner = max(range(3),key=gain.__getitem__)
            if gain[winner] <= 1e-12:
                winner = 0
            if winner:
                current = rows[winner-1].scores()
        choices = _ties(current)
        a = choices[0] if len(choices)==1 else self.rng.choice(choices)
        if path:
            estimates = [direct[a]]+[row.price.rate(a) for row in rows]
            nulls = [passive]+[.5+row.total/(1+row.t) for row in rows]
        else:
            estimates, nulls = [direct[a],.5,.5], [.5]*3
        self.old[key] = estimates, nulls
        self.chosen[winner] += 1
        self.pending = raw,key,a
        return a

    def learn(self,y):
        if self.pending is None:
            raise RuntimeError("No outstanding action")
        self.views.learn(self.pending[-1],y[self.v],.95)
        before = self.drop
        super().learn(y)
        if self.drop != before:
            # The new ledger reindexes past bills, not these forecasts.
            # Do not reward a prediction that was never made.
            self.gains.clear()
            self.old.clear()
