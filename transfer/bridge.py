"""A change in return address is not a deletion of sensory information.

One Context controller with its ordinary sensory prices, sites, motion,
alignments and comparison of paid forecasts. Only a supported pairing
of words earns a common address. Retain the difference for pricing a
departure, including joint dependence with events on the preceding trip.
"""
from dataclasses import replace

from graph_agent.revisit import _Views
from graph_agent.routes import ContextAgent
from transfer.facets import Facets
from transfer.quotient import Patient, direction


class RawQuotes(_Views):
    """Ordinary sensory account still sees the complete current reading."""
    def read(self, coarse, price):
        return super().read(self.current, price)


class Bridge:
    """One bounded reindex of paid history. A rejected pairing costs no replay."""
    retain = True

    def __init__(self,n_inputs,n_actions,value_index,seed=0):
        self.args = n_inputs,n_actions,value_index,seed
        self.v = value_index
        self.model = ContextAgent(*self.args)
        self.prefix = []
        self.pending = self.drop = self.mask = self.next = None

    def raw(self,x):
        return self.model._frame(x)

    def convert(self,x):
        if self.mask is None:
            return x
        bits = self.raw(x)
        delta = self.mask if bits[self.drop] else 0
        coarse = tuple(v ^ ((delta >> i) & 1) for i,v in enumerate(bits))
        return coarse[:self.v]+(x[self.v],)+coarse[self.v:]

    def act(self,x):
        if self.mask is None:
            return self.model.step(x)
        raw = self.raw(x)
        y = self.convert(x)
        f = self.raw(y)
        if f not in self.model.trips:
            self.model.trips[f] = Facets(self.args[1],True)
        self.model.trips[f].arrive(raw[self.drop])
        if self.retain:
            self.model.views.current = raw
        return self.model.step(y)

    def step(self,x):
        if self.pending is not None:
            raise RuntimeError("Learn before acting again")
        if self.next is not None and self.raw(x) != self.next:
            raise ValueError("Changed the arrival")
        action = self.act(x)
        self.pending = tuple(x),action
        return action

    def learn(self,y):
        if self.pending is None:
            raise RuntimeError("No outstanding choice")
        x,a = self.pending
        self.next = self.raw(y)
        self.model.learn(self.convert(y))
        self.pending = None
        if self.prefix is None:
            return
        forecast = self.model.last_decision.ordinary.forecast
        self.prefix.append((x,a,tuple(y),forecast))
        if len(self.prefix) not in Patient.attempts:
            return
        self.inspection = len(self.prefix)
        self.mask = direction(self.raw(z) for z,_,_,_ in self.prefix)
        if self.mask is not None:
            self.drop = (self.mask & -self.mask).bit_length()-1
            self.reindex()
        if self.mask is not None or len(self.prefix) == Patient.attempts[-1]:
            self.prefix = None

    def reindex(self):
        old = self.model
        self.model = ContextAgent(*self.args)
        if self.retain:
            self.model.views = RawQuotes(self.model.d,self.args[1])
        for x,a,y,forecast in self.prefix:
            self.act(x)
            f,_,bits = self.model.pending
            self.model.pending = f,a,bits
            # Rebuild forecasts needed by internal learning, but new
            # accounts may not claim to have originated earlier quotes.
            # The trip's sensory comparator is the paid one.
            decision = self.model.last_decision
            self.model.last_decision = replace(decision, ordinary=replace(decision.ordinary,forecast=forecast))
            self.model.learn(self.convert(y))
        # Replay may draw different tie breaks. Do not spend the actor's
        # next draws for hypothetical choices on old observations.
        self.model.rng.setstate(old.rng.getstate())
        self.model._route_rng.setstate(old._route_rng.getstate())


class Veil(Bridge):
    """Ablation: only the sensory account loses the original reading."""
    retain = False
