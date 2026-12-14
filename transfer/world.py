"""A scorer, never imported by a controller. Uses the historic paired payment loop."""
from copy import deepcopy
from dataclasses import replace
from random import Random
from time import process_time

from occasion.field import Field
from transfer.recoding import code, pack
from graph_agent.routes import suffix


class Mirror:
    """Fixed action tapes give the same sensor stream in the three moving twins.

    Keep the old frames, action-dependent destinations and reward noise.
    Change only which signal prices the paid command. A random nuisance
    and a useful bit are *equally easy* to find by looking at the frames.
    """
    def __init__(self, namespace, area, i, task, law):
        world = self.field = Field(area, i, task, namespace=namespace)
        layout, _, law = law.rpartition("_")
        self.layout, self.law = layout or "axis", law
        prefix = f"{namespace}:{area}:{i}:{task}:"
        rng = Random(prefix + "appearance")
        self.order = rng.sample(range(5), 5)
        self.flip = [rng.randrange(2) for _ in self.order]
        self.extra = self.order.index(4)
        self.v = rng.randrange(6)
        self.table, self.direction = code(self.layout, len(self.order), self.extra, prefix + "optics")
        rng = Random(prefix + "uncontrolled")
        self.side = [rng.randrange(2) for _ in range(world.total+1)]
        if law == "still":
            self.side = [0] * len(self.side)
        self.forks, self.signs = {}, []
        offset = 0
        legs = []
        for j, leg in enumerate(world.legs[:-1]):
            t = offset + leg.fork
            self.forks[t] = j
            self.signs.append(leg.sign)
            # Replace only the label for the *scorer*. The actor receives
            # the original frames through input() and the actual payments.
            legs.append(replace(leg, sign=self.effective(leg.sign, self.side[t])))
            offset += len(leg.frames)
        world.legs = (*legs, world.legs[-1])
        self.probes = {world.cut-2, (world.cut+len(legs))//2, len(legs)-3}
        self.when = list(self.forks)
        self.details, self.trials = [], []
        self.probe_cpu = 0.0

    def effective(self, sign, bit):
        if self.law in ("free","still"):
            return sign
        if self.law == "here":
            return bit
        if self.law == "joint":
            return sign ^ bit
        raise ValueError(f"Unknown signal law: {self.law}")

    def encode(self, raw, bit):
        data = (*raw, bit)
        bits = tuple(data[k] ^ b for k, b in zip(self.order, self.flip, strict=True))
        return self.table[pack(bits)] if self.table is not None else bits

    def input(self, x, bit):
        i = self.field.index
        w = self.encode(x[:i]+x[i+1:], bit)
        return w[:self.v] + (x[i],) + w[self.v:]

    def intervene(self, policy, y, t):
        """Two honest copies *before* learn(y). Stop both before the next price."""
        start = process_time()
        j = self.forks[t]
        sides = []
        for bit in (0,1):
            copy = deepcopy(policy)
            x = self.input(y, bit)
            copy.learn(x)
            move = copy.step(x)
            best = self.field.best[self.effective(self.signs[j], bit)]
            case = dict(action=move, best=best)
            agent = getattr(copy, "model", copy)
            if hasattr(agent, "trips"):
                key = agent.pending[0]
                trip = suffix(agent.trail, key)
                quote = agent.last_decision.marked
                cue = {self.encode(self.field.frames[k], b) for k in (0,1) for b in (0,1)}
                gap = len(trip) if trip else None
                tag = quote.mark if quote else None
                paired = bool(tag and tag[0] == "pair")
                event = tag[1] if paired else tag
                case.update(gap=gap, correct_return=gap == t-self.when[j-1],
                            marked=quote is not None, cue=event in cue, mark=tag,
                            slot=quote.slot if quote else None,
                            residual=tag == ("reading",) or paired, combined=paired,
                            paired_cue=paired and event in cue)
            sides.append(case)
        self.details.append({"visit":j, "tick":t, "sides":sides})
        self.probe_cpu += process_time()-start

    def pair(self, build=None, saved=None):
        return self.field.pair(build=build, saved=saved)

    def play(self, factory, *, probe=False):
        panel = self
        class Input:
            def __init__(self, n, k, v, seed):
                self.agent = factory(n+1, k, panel.v, seed)
                self.t = 0
                self.watch = probe and not panel.trials
                panel.trials.append(self.agent)

            def step(self, x):
                return self.agent.step(panel.input(x, panel.side[self.t]))

            def learn(self, y):
                self.t += 1
                if self.watch and panel.forks.get(self.t) in panel.probes:
                    panel.intervene(self.agent, y, self.t)
                self.agent.learn(panel.input(y, panel.side[self.t]))

        tapes, scores = self.pair(build=Input)
        if self.pair(saved=tapes)[1] != scores:
            raise RuntimeError("Payments could not be reconstructed")
        return tapes, scores
