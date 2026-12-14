"""When a reading changes role, inventory misses without conditioning on success.

Every case pays three real lives: A-A-A, A-B-B and A-B-A. Rosters,
deadlines, latent signs, A/B rules and scoring subsets are evaluator-only.
No forced continuation after different feedback.
"""
from dataclasses import replace
from itertools import accumulate
from random import Random
from statistics import fmean

from transfer.world import Mirror


METRICS = ("earned","acquired","first16","switch","back16","returned","guard",
           "stayed_a","stayed_b","switch_effect","return_effect","all_six")


def signal(role, sign, bit):
    if role == "free":
        return sign
    if role == "here":
        return bit
    if role == "joint":
        return sign ^ bit
    raise ValueError(f"Unknown role {role}")


class Cycle(Mirror):
    def __init__(self, namespace, area, i, task, law):
        layout, a, b = law.split("_")
        if a == b:
            raise ValueError("A switch must change the role")
        super().__init__(namespace,area,i,task,layout+"_free")
        self.law = law
        prefix = f"{namespace}:{area}:{i}:{task}:"
        f = self.field
        rng = Random(prefix+"switches")
        span = f.spec.encounters
        self.one, self.two = tuple(accumulate(rng.randint(4*span//5,6*span//5) for _ in range(2)))
        count = self.two + rng.randint(4*span//5,6*span//5)
        f.spec = replace(f.spec,encounters=count)
        f.cut = self.one
        self.raw = tuple(f.schedule(Random(prefix+"long-path"),Random(prefix+"long-draws")))
        f.legs = self.raw
        f.total = sum(len(x.frames) for x in self.raw[:-1])
        rng = Random(prefix+"long-side")
        self.side = [rng.randrange(2) for _ in range(f.total+1)]
        self.when = []
        self.end = []
        direction = []
        total = 0
        for x in self.raw[:-1]:
            self.when.append(total+x.fork)
            self.end.append(total+x.bill+1)
            direction.append(tuple(signal(r,x.sign,self.side[total+x.fork]) for r in (a,b)))
            total += len(x.frames)
        self.forks = {t:j for j,t in enumerate(self.when)}
        self.probes = set()
        self.spans = range(self.one),range(self.one,self.two),range(self.two,count)
        self.affected = [x != y for x,y in direction]
        self.bills = [
            [d[int(self.one <= j < stop)] for j,d in enumerate(direction)]
            for stop in (self.one,count,self.two)
        ]
        self.want = [[f.best[x] for x in row] for row in self.bills]

    def _check(self, left, right, boundary):
        a,b = left
        c,d = right
        limit = self.field.total
        for j,(x,y) in enumerate(zip(b,d,strict=True)):
            if x != y:
                if j < boundary or not self.affected[j]:
                    raise ValueError("Unexpected divergence in rewards")
                limit = self.end[j]
                break
        if a[:limit] != c[:limit]:
            raise ValueError("Divergence before the first differing bill")

    def metric(self, moves, incomes):
        def rate(path, span, affected=True, first=False, target=None):
            events = [j for j in self.spans[span] if self.affected[j] == affected]
            if len(events) < 16:
                raise ValueError("Insufficient events for paired diagnostic")
            chosen = events[:16] if first else events[-16:]
            answers = self.want[path if target is None else target]
            return 100 * fmean(moves[path][j] == answers[j] for j in chosen)

        acquired = rate(0,0)
        switch = rate(1,1)
        returned = rate(2,2)
        guard = min(rate(1,1,False),rate(1,2,False),rate(2,2,False))
        stayed_a = min(rate(0,1),rate(0,2))
        stayed_b = rate(1,2)
        all_six = min(acquired,switch,returned,guard,stayed_a,stayed_b) >= 200/3
        return dict(earned=fmean(incomes), acquired=acquired,
                    first16=rate(1,1,first=True), switch=switch,
                    back16=rate(2,2,first=True), returned=returned,
                    guard=guard, stayed_a=stayed_a, stayed_b=stayed_b,
                    switch_effect=switch-rate(0,1,target=1),
                    return_effect=returned-rate(1,2,target=2),
                    all_six=100*int(all_six),turns=3*self.field.total)

    def pair(self, build=None, saved=None):
        if (build is None) == (saved is None):
            raise ValueError("Exactly one evidence source")
        if saved is not None and len(saved) != 3:
            raise ValueError("All three branches required")
        f = self.field
        tapes, moves, incomes = [], [], []
        try:
            for n,row in enumerate(self.bills):
                f.legs = (*[replace(x,sign=s) for x,s in zip(self.raw[:-1],row,strict=True)], self.raw[-1])
                tape, choices, stats = f.life(False,build,None if saved is None else saved[n])
                tapes.append(tape)
                moves.append(choices)
                incomes.append(stats["earned"])
        finally:
            f.legs = self.raw
        self._check(tapes[0],tapes[1],self.one)
        self._check(tapes[1],tapes[2],self.two)
        return tapes, self.metric(moves,incomes)
