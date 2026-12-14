"""What if another job intervenes before the consequences of my action?

From development/: python -m eval.scripts.effect_mixed --example 0
"""

from dataclasses import dataclass
from itertools import product
from random import Random
from statistics import mean

from eval.scripts.effect_local import Local, donor_tape, one_return, rate
from eval.scripts.quiet_probe import paired
from eval.scripts.revision_blind import TRIALS, Informed, Tape
from eval.scripts.revision_probe import main
from research.effect_agent import EffectAgent
from research.life_agent import SeparateAgent

N, START = 16, 2930000
SITES = ("use", "gap", "yoked", "cost")
ROLES = (*SITES, "cue", "answer")


class Myopic(EffectAgent):
    anticipate_return = False


class Next(EffectAgent):
    continuation = staticmethod(one_return)


class Choice(EffectAgent):
    def memory_type(self, renewal):
        model = super().memory_type(renewal)
        for action in model.actions:
            action.log_mass = [float("-inf"), 0.0, float("-inf"), float("-inf")]
        return model


ACTORS = {"previous": SeparateAgent, "choice": Choice, "now": Myopic, "next": Next, "carry": EffectAgent}
POLICIES = ("informed", *ACTORS)


@dataclass(frozen=True)
class Event:
    frame: tuple[int, ...]
    role: str
    coin: float
    target: int = 0
    early: bool = False
    cue: int = 0


class Field:
    """One fixed, randomized frame encoding per life. No role reaches the actor."""

    def __init__(self, i, start=START, *, roles=SITES):
        self.sites = roles
        base = Tape(i, start=start)
        self.seed = base.seed
        rng = Random(self.seed + 311)
        order = rng.sample(range(3), 3)
        mask = rng.choices(range(2), k=3)

        def encode(*bits):
            return tuple(bits[k] ^ m for k, m in zip(order, mask))

        sites = dict(zip(roles, rng.sample([encode(0, x, y) for x, y in product(range(2), repeat=2)], 4)))
        targets = {k: rng.randrange(2) for k in roles}
        self.events = []
        for t, r in enumerate(base.rounds[:-1]):
            self.events.append(Event(encode(1, 0, r.cue), "cue", r.coins[0]))
            for k, coin in zip(rng.sample(roles, len(r.coins) - 2), r.coins[1:-1]):
                self.events.append(Event(sites[k], k, coin, targets[k]))
            early = any(c <= t < c + 24 for c in base.cuts)
            self.events.append(
                Event(encode(1, 1, r.unrelated), "answer", r.coins[-1], r.target, early, r.cue)
            )
        self.end = encode(1, 0, base.rounds[-1].cue)
        times = [j for j, e in enumerate(self.events) if e.role == "yoked"]
        self.replay = {}
        if times:
            self.replay = dict(zip(times, donor_tape(rng.getrandbits(64), targets["yoked"], times)))


@dataclass
class Result:
    tape: int
    policy: str
    role: str
    n: int = 0
    earned: int = 0
    expected: float = 0.0
    rested: int = 0
    switched: int = 0
    flips: int = 0
    weight: float = 0.0
    choice: float = 0.0
    correct: int = 0
    early: int = 0


def live(i, field, p, *, actor=None, trace=False, site_rate=None):
    if actor is None and p != "informed":
        actor = ACTORS[p](3, field.seed)
    if p == "informed":
        memory = Informed(field.seed)
        specialists = {k: Local(field.seed + j + 1, "carry") for j, k in enumerate(field.sites)}
    x = (*field.events[0].frame, 0.5)
    results = {k: Result(i, p, k) for k in (*field.sites, "cue", "answer")}
    previous = {}
    shown = False
    for t, e in enumerate(field.events):
        if x[:-1] != e.frame:
            raise AssertionError("Skipped an observation")
        k = e.role
        r = results[k]
        r.n += 1
        if p == "informed":
            if k == "cue":
                u = 0
            elif k == "answer":
                u = memory.choose(e.cue)
            else:
                u = specialists[k].choose(t)
        else:
            u = actor.step(x)
            if isinstance(actor, EffectAgent):
                d = actor.last_decision.offer
                r.weight += d.current.weights[1]
                if k in field.sites:
                    r.choice += d.current.plain.uses[e.target]
                if d.ties == (u,) and d.base[u] + 1e-10 < d.base[1 - u]:
                    r.flips += 1
                    if trace and not shown and k in field.sites and r.n > 40:
                        print(f"Decision {t + 1}, before feedback. Visit {r.n} at {e.frame}.")
                        print(actor.last_decision.explain())
                        print(f"Evaluator only: role {k}, target {e.target}.")
                        shown = True

        if k == "cue":
            prob = 0.5
        elif k == "answer":
            hit = u == e.target
            r.correct += hit
            r.early += hit and e.early
            prob = 0.85 if hit else 0.15
        else:
            take = u == e.target
            prob = 0.5
            if k in previous:
                stamp, old, outcome = previous[k]
                if site_rate is None:
                    prob = rate(k, take, old, t - stamp >= 8, field.replay.get(t, False))
                else:
                    prob = site_rate(k, take, old, outcome, t - stamp >= 8)
                r.switched += take != old
            r.rested += not take
        y = int(e.coin < prob)
        if k in field.sites:
            previous[k] = t, take, y
        r.expected += prob
        r.earned += y
        frame = field.events[t + 1].frame if t + 1 < len(field.events) else field.end
        x = (*frame, y)
        if p != "informed":
            actor.learn(x)
        elif k == "answer":
            memory.update(e.cue, u, y)
        elif k in field.sites:
            specialists[k].observe(u, y)
    if hasattr(actor, "motion") and actor.motion.events != len(field.events):
        raise AssertionError("Incorrect number of decisions")
    if trace and not shown:
        print("No strict reversal after 40 visits.")
    return list(results.values())


def block(i, start=START):
    field = Field(i, start)
    return [r for p in POLICIES for r in live(i, field, p)]


def display(rows, policies=POLICIES, *, sites=SITES):
    roles = (*sites, "cue", "answer")
    target = policies[-1]
    by = {(r.tape, r.policy, r.role): r for r in rows}
    keys = set(product(range(N), policies, roles))
    if set(by) != keys or len(keys) != len(rows):
        raise ValueError("Missing or repeated life")
    for r in rows:
        if r.n != by[r.tape, target, r.role].n or not 0 <= r.earned <= r.n or r.n == 0:
            raise ValueError("Mismatched opportunity counts")
        if r.role in ("cue", "answer") and (r.n != TRIALS or not 0 <= r.early <= 48):
            raise ValueError("Mismatched remapping")
    print(
        "Reward/step, direct expected reward/visit, answer correct, early after changes. Realized site rewards:",
        *sites,
    )
    scores = {}
    for p in policies:
        groups = [[by[i, p, k] for k in roles] for i in range(N)]
        scores[p] = [
            [
                sum(r.earned for r in group) / sum(r.n for r in group),
                sum(r.expected for r in group[:4]) / sum(r.n for r in group[:4]),
                group[-1].correct / TRIALS,
                group[-1].early / 48,
                *(r.earned / r.n for r in group[:4]),
            ]
            for group in groups
        ]
        print(f"{p:10}", *(f"{mean(v):.4f}" for v in zip(*scores[p])))
    print(target, "minus control, paired SE over entire lives.")
    for p in policies[:-1]:
        differences = list(zip(*([x - y for x, y in zip(a, b)] for a, b in zip(scores[target], scores[p]))))
        print(
            f"{p:10} overall {paired(differences[0])}, delayed {paired(differences[2])}, "
            f"{sites[0]} {paired(differences[4])}, {sites[2]} {paired(differences[6])}, {sites[3]} {paired(differences[7])}, "
            f"{sum(d > 0 for d in differences[0])} wins / {sum(d == 0 for d in differences[0])} ties"
        )
    print(
        "Site: mean visits, alternative, switch, strict flip, ordinary mass, previous choice mass, expected; Now alternative."
    )
    for k in sites:
        g = [by[i, target, k] for i in range(N)]
        numbers = [mean(r.n for r in g)]
        numbers.extend(
            mean(getattr(r, f) / r.n for r in g)
            for f in ("rested", "switched", "flips", "weight", "choice", "expected")
        )
        if "now" in policies:
            numbers.append(mean(by[i, "now", k].rested / r.n for i, r in enumerate(g)))
        print(f"{k:10}", *(f"{x:.4f}" for x in numbers))


def example(i):
    print(*live(i, Field(i), "carry", trace=True), sep="\n")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
