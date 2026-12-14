"""Sweep hidden switch dates with *literally* unchanging incumbent payoffs.

For a particular switch date, the actions/feedback stream is identical
to the stable one up to the first test. All switch dates having the
same first test therefore have the same complete response, not just
the same prefix. Replay one paid life per unique test date, retain
a no-test group if present. No simulator state ever reaches a policy.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import product
from random import Random
from statistics import fmean

from revisit.contest_actors import PRODUCT, build
from revisit.pilot import seed
from revisit.track import canonical

TURN_COUNT = 384
DATES = range(96, 256)
ACTORS = ("candidate", "linked", "no-clock", "no-price", "period16", "period36", "period64")


class Last:
    """A rival for deterministic rewards. Never consult an unchosen offer."""

    def __init__(self, identity, period):
        self.rng = Random(identity)
        self.last = [None, None]
        self.age = [0, 0]
        self.period = period

    def step(self, x):
        fresh = [a for a, r in enumerate(self.last) if r is None]
        if fresh:
            self.a = self.rng.choice(fresh)
        elif max(self.age) >= self.period:
            self.a = self.age.index(max(self.age))
        else:
            self.a = int(self.last[1] > self.last[0])
        return self.a

    def learn(self, y):
        self.last[self.a] = y[-1]
        self.age[self.a] = 0
        self.age[1 - self.a] += 1


def policy(name):
    if name not in ACTORS:
        raise KeyError(name)
    if name.startswith("period"):
        return partial(Last, period=int(name[6:]))
    return build(name)


@dataclass(frozen=True)
class Quiet:
    usual: float
    inferior: float
    old: int
    noise: bool

    def tag(self):
        return f"still|{self.usual}|{self.inferior}|{self.old}|{int(self.noise)}"

    def run(self, make, cut):
        # Everything other than the reward is generated before any action.
        rng = Random(seed(self.tag() + "|schedule"))
        frames = [tuple(rng.choices((0, 1), k=3)) if self.noise else (0, 0, 0) for _ in range(TURN_COUNT + 1)]
        actor = make(seed(self.tag() + "|actor"))
        x = (*frames[0], 0.5)
        actions = []
        payments = []
        strict = []
        for t in range(TURN_COUNT):
            a = actor.step(x)
            if a not in (0, 1):
                raise ValueError("Not a paid choice")
            snap = getattr(actor, "last_decision", None)
            strict.append(snap is not None and snap.recheck)
            reward = self.usual if a == self.old else 0.95 if t >= cut else self.inferior
            x = (*frames[t + 1], reward)
            actor.learn(x)
            actions.append(a)
            payments.append(reward)
        return actions, payments, strict


def first(tape, old, t):
    return next((j for j in range(t, TURN_COUNT) if tape[j] != old), TURN_COUNT)


def sweep(case, make, dates=DATES):
    actions, y, strict = case.run(make, TURN_COUNT)

    def response(t):
        if t == TURN_COUNT:
            return actions, y
        a, r, _ = case.run(make, t)
        if actions[: t + 1] != a[: t + 1] or y[:t] != r[:t] or y[t] == r[t]:
            raise ArithmeticError("First informative action not shared")
        return a, r

    firsts = [first(actions, case.old, t) for t in dates]
    outcomes = {t: response(t) for t in sorted(set(firsts))}
    delays = [t - d for d, t in zip(dates, firsts, strict=True)]
    receipts = [outcomes[t] for t in firsts]
    steady = 100 * fmean(y)
    improved = 100 * fmean(fmean(r) for a, r in receipts)
    check = [int(t < TURN_COUNT) for t in firsts]
    known = [
        int(t < TURN_COUNT and min(actions[:d].count(i) for i in (0, 1)) >= 1)
        for t, d in zip(firsts, dates, strict=True)
    ]
    return {
        "earned": 0.5 * (steady + improved),
        "steady": steady,
        "stable_loss": 100 * case.usual - steady,
        "improved": improved,
        "changed_after": 100 * fmean(fmean(r[d:]) for (a, r), d in zip(receipts, dates, strict=True)),
        "latency": fmean(delays),
        "longest": max(delays),
        "first_third": 100 * fmean(3 * (t - d) < TURN_COUNT - d for t, d in zip(firsts, dates, strict=True)),
        "actual_test": 100 * fmean(check),
        "known_test": 100 * fmean(known),
        "strict_test": 100 * fmean(k and strict[t] for k, t in zip(known, firsts, strict=True)),
        "finish": 100 * fmean(fmean(x != case.old for x in a[-12:]) for a, r in receipts),
        "distinct": len(outcomes),
    }


def worker(case):
    return {key: sweep(case, policy(key)) for key in ACTORS}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    args = cli.parse_args()
    cases = [Quiet(*x) for x in product((0.55, 0.65, 0.75, 0.85), (0.15, 0.35), (0, 1), (False, True))]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        table = dict(zip(cases, pool.map(worker, cases), strict=True))

    def mean(select):
        return {
            k: {m: fmean(row[k][m] for c, row in table.items() if select(c)) for m in table[cases[0]][k]}
            for k in ACTORS
        }

    out = {
        "product": PRODUCT,
        "dates_per_case": len(DATES),
        "all": mean(lambda c: True),
        "group": {str(x): mean(lambda c, x=x: c.usual == x) for x in (0.55, 0.65, 0.75, 0.85)},
        "cases": {c.tag(): v for c, v in table.items()},
    }
    print(canonical(out).decode())


if __name__ == "__main__":
    main()
