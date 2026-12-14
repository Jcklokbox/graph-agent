"""Frequent and rare feeding opportunities while an old cue still matters.

From development/: python -m eval.scripts.life_meadow --example 0
"""

from dataclasses import dataclass
from itertools import product
from random import Random
from statistics import mean

from eval.scripts.life_replay import NEW
from eval.scripts.quiet_probe import paired
from eval.scripts.return_scale import EveryStep
from eval.scripts.revision_blind import TRIALS, Informed, Tape
from eval.scripts.revision_probe import Direct, main
from research.draw_agent import DrawNow
from research.life_agent import LifeAgent, SeparateAgent
from research.season_agent import SeasonAgent

N, START = 16, 2331000
SITES = ("frequent-step", "frequent-visit", "rare-step", "rare-visit")
ROLES = (*SITES, "cue", "answer")


class Sample(DrawNow, LifeAgent):
    """DrawNow's alternative acting rule, with LifeAgent's ordinary predictor."""


ACTORS = {"season": SeasonAgent, "every": EveryStep, "sample": Sample, "separate": SeparateAgent, **NEW}
POLICIES = ("direct", "informed", *ACTORS)


@dataclass(frozen=True)
class Opportunity:
    frame: tuple[int, ...]
    role: str
    coin: float
    incumbent: int = 0
    high: bool = False
    cue: int = 0
    target: int = 0
    early: bool = False


class Meadow:
    """The schedule is independent of the action. Only the chosen payoff is seen."""

    def __init__(self, i, start=START):
        base = Tape(i, start=start)
        self.seed = base.seed
        rng = Random(self.seed + 1031)
        order = rng.sample(range(3), 3)
        mask = rng.choices(range(2), k=3)

        def encode(*bits):
            return tuple(bits[j] ^ m for j, m in zip(order, mask))

        frames = dict(zip(SITES, rng.sample([encode(0, x, y) for x, y in product(range(2), repeat=2)], 4)))
        fixed = {k: rng.randrange(2) for k in SITES}
        high = {k: rng.randrange(2) for k in SITES}
        last = {}
        self.events = []
        for t, r in enumerate(base.rounds[:-1]):
            self.events.append(Opportunity(encode(1, 0, r.cue), "cue", r.coins[0]))
            for coin in r.coins[1:-1]:
                k = rng.choices(SITES, weights=(3, 3, 1, 1))[0]
                now = len(self.events)
                gap = now - last.get(k, now)
                last[k] = now
                h = 0.10 if k.endswith("visit") else 1 - 0.975**gap
                redraw, next_high = rng.random(), rng.randrange(2)
                if redraw < h:
                    high[k] = next_high
                self.events.append(Opportunity(frames[k], k, coin, fixed[k], bool(high[k])))
            early = any(c <= t < c + 24 for c in base.cuts)
            self.events.append(
                Opportunity(
                    encode(1, 1, r.unrelated), "answer", r.coins[-1], cue=r.cue, target=r.target, early=early
                )
            )
        self.end = encode(1, 0, base.rounds[-1].cue)


@dataclass
class Result:
    tape: int
    policy: str
    role: str
    n: int = 0
    earned: int = 0
    correct: int = 0
    early: int = 0
    high: int = 0
    tried: int = 0
    rich: int = 0
    visits: float = 0.0
    useful: float = 0.0
    ordinary: float = 0.0
    old_count: float = 0.0
    other_count: float = 0.0

    def observe(self, e, u):
        self.n += 1
        if e.role == "cue":
            p = 0.5
        elif e.role == "answer":
            hit = u == e.target
            self.correct += hit
            self.early += hit and e.early
            p = 0.85 if hit else 0.15
        else:
            tried = u != e.incumbent
            self.high += e.high
            self.tried += tried
            self.rich += tried and e.high
            self.correct += tried == e.high
            p = (0.9 if e.high else 0.3) if tried else 0.6
        y = int(e.coin < p)
        self.earned += y
        return y

    def allocation(self):
        # Expected gain per visit over redistributing the SAME number
        # of alternative choices uniformly within this site and life.
        return 0.6 * (self.rich - self.high * self.tried / self.n) / self.n


def live(i, world, p, actor=None):
    if actor is None:
        actor = ACTORS[p](3, world.seed) if p in ACTORS else Direct(world.seed, True)
    informed = Informed(world.seed) if p == "informed" else None
    rows = {role: Result(i, p, role) for role in ROLES}
    x = (*world.events[0].frame, 0.5)
    for t, e in enumerate(world.events):
        if x[:-1] != e.frame:
            raise AssertionError("Skipped real observation")
        row = rows[e.role]
        if informed is not None and e.role == "cue":
            u = 0
        elif informed is not None and e.role == "answer":
            u = informed.choose(e.cue)
        else:
            u = actor.step(x)
        if isinstance(actor, LifeAgent):
            d = actor.last_decision.offer.current
            row.visits += d.plain.visit_weight
            row.useful += d.plain.useful
            row.ordinary += d.weights[1]
            if e.role in SITES and len(d.plain.clocks) == 2:
                row.old_count += d.plain.clocks[e.incumbent].useful
                row.other_count += d.plain.clocks[1 - e.incumbent].useful
        y = row.observe(e, u)
        frame = world.events[t + 1].frame if t + 1 < len(world.events) else world.end
        x = (*frame, y)
        if informed is not None and e.role == "answer":
            informed.update(e.cue, u, y)
        elif informed is None or e.role != "cue":
            actor.learn(x)
    if hasattr(actor, "motion") and actor.motion.events != len(world.events):
        raise AssertionError("Wrong number of real outcomes")
    return list(rows.values())


def block(i):
    world = Meadow(i)
    return [r for p in POLICIES for r in live(i, world, p)]


def display(rows, policies=POLICIES):
    keys = set(product(range(N), policies, ROLES))
    table = {(r.tape, r.policy, r.role): r for r in rows}
    if set(table) != keys or len(table) != len(rows):
        raise ValueError("Missing or repeated life")
    for r in rows:
        ref = table[r.tape, policies[-1], r.role]
        if r.n != ref.n or r.high != ref.high or not 0 <= r.earned <= r.n or r.n == 0:
            raise ValueError("Mismatched opportunity counts")
        if r.role in SITES and (
            r.correct != r.n - r.tried - r.high + 2 * r.rich or not 0 <= r.rich <= min(r.tried, r.high)
        ):
            raise ValueError("Invalid allocation")
    print(
        "Lifetime reward/step, direct correct, try share, allocation gain, delayed correct, first 24 after remap."
    )
    scores = {}
    for p in policies:
        groups = [[table[i, p, k] for k in ROLES] for i in range(N)]
        scores[p] = [sum(x.earned for x in g) / sum(x.n for x in g) for g in groups]
        numbers = [mean(scores[p])]
        for field in ("correct", "tried"):
            numbers.append(
                mean(sum(getattr(x, field) for x in g[:4]) / sum(x.n for x in g[:4]) for g in groups)
            )
        numbers.append(
            mean(sum(x.n * x.allocation() for x in g[:4]) / sum(x.n for x in g[:4]) for g in groups)
        )
        numbers += [mean(g[-1].correct / TRIALS for g in groups), mean(g[-1].early / 48 for g in groups)]
        print(f"{p:10}", *(f"{v:.4f}" for v in numbers))
    target = policies[-1]
    print(f"{target} minus control, lifetime reward per decision; paired SE over entire lives.")
    for p in policies[:-1]:
        d = [a - b for a, b in zip(scores[target], scores[p])]
        print(f"{p:10} {paired(d)}, {sum(x > 0 for x in d)} wins / {sum(x == 0 for x in d)} ties")
    print(
        f"{target} by site: mean opportunities, visit-clock weight, useful count, ordinary mass, correct, try share, allocation."
    )
    for k in SITES:
        g = [table[i, target, k] for i in range(N)]
        numbers = [mean(r.n for r in g)]
        numbers.extend(
            mean(getattr(r, f) / r.n for r in g) for f in ("visits", "useful", "ordinary", "correct", "tried")
        )
        numbers.append(mean(r.allocation() for r in g))
        print(f"{k:16}", *(f"{v:.4f}" for v in numbers))

    if "separate" in policies:
        print("Separate counts: constant action, changing action, fraction correct")
        for k in SITES:
            g = [table[i, "separate", k] for i in range(N)]
            print(
                f"{k:16}",
                *(
                    f"{mean(getattr(r, f) / r.n for r in g):.4f}"
                    for f in ("old_count", "other_count", "correct")
                ),
            )


def example(i):
    print(*live(i, Meadow(i), "life"), sep="\n")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
