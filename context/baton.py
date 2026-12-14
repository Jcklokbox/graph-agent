"""Did one paid discovery direct the next check elsewhere?

Nine worlds per calendar. The old winners A and B differ between
two contexts. C and D used to be equally poor. At an unannounced
time C, D or neither becomes profitable *in each context*. All nine
possibilities exist before play. Only the scorer knows the labels.
"""

from copy import deepcopy
from hashlib import sha256
from itertools import combinations, product
from math import sqrt
from pathlib import Path
from random import Random
from statistics import fmean, variance

from graph_agent.routes import ContextAgent

from context import confirm
from occasion.field import REGIONS, Field, Region

PANEL = "checks:context:carry:1"
EXTRA = (Path(confirm.__file__), *confirm.EXTRA)
ROSTER = {k: k for k in ("candidate", "no_exchange", "oldest", "gate", "supported", "linked", "notebook")}
CELLS = 4
SAMPLE = tuple(range(CELLS))
COUNT = 12 * CELLS
WINDOW = 12
STILL = (None, None)


class Offer(Field):
    def __init__(self, i, namespace):
        if not 0 <= i < COUNT:
            raise ValueError("Unregistered calendar")
        rnd = Random(sha256(f"{namespace}:{i}:offers".encode()).digest())
        place = "carry"
        if place in REGIONS:
            raise RuntimeError("Dirty harness")
        count = rnd.randint(192, 228)
        mode = "early" if i % 2 == 0 else "destination"
        REGIONS[place] = Region(4, count, 3 if i % 4 >= 2 else 0, 2, (1, 3), (1, 3), True)
        try:
            super().__init__(place, i, mode, namespace)
        finally:
            del REGIONS[place]
        self.outsiders = tuple(a for a in range(4) if a not in self.best)
        for prices in self.rates:
            poor = rnd.uniform(0.10, 0.25)
            for a in self.outsiders:
                prices[a] = poor
        self.plans = tuple(product((None, *self.outsiders), repeat=2))

    def visit(self, plan, actor=None, receipt=None):
        """One autonomous life. Commit to a command before its payment."""
        if (actor is None) == (receipt is None):
            raise ValueError("Need one actor or receipt")
        log, bills, moves, income = [], [], [], []
        old = 0.5
        for t, leg in enumerate(self.legs[:-1]):
            frames = list(leg.frames) + [self.legs[t + 1].frames[0]]
            for j, rate in enumerate(leg.values):
                a = actor.step(self.see(frames[j], old)) if actor is not None else int(receipt[0][len(log)])
                if a not in range(4):
                    raise ValueError("Wrong action")
                log.append(str(a))
                if j == leg.fork:
                    selected = a
                    moves.append(a)
                    frames[-2] = 12 + self.routing[a]
                if j == leg.bill:
                    wins = t >= self.cut and selected == plan[leg.sign]
                    price = self.new if wins else self.rates[leg.sign][selected]
                    rolls = leg.draws[selected]
                    rate = fmean(z < price for z in rolls) if rolls else price
                    bills.append(rate)
                old = rate
                income.append(rate)
                if actor is not None:
                    actor.learn(self.see(frames[j + 1], rate))
        tape = ["".join(log), bills]
        if receipt is not None and receipt != tape:
            raise ValueError("Corrupt tape")
        start = sum(len(z.frames) for z in self.legs[: self.cut])
        return tape, moves, 100 * fmean(income), 100 * fmean(income[start:])

    def branch(self, actor):
        """Share a prefix only while every observation and action is identical.

        Copy the entire learner, including its RNG, before learning from
        a distinguishing bill. No surviving copy can see another copy.
        The independent serial implementation replays every generated
        receipt and also generates fresh actions on the audit calendars.
        """
        receipts = {p: ([], []) for p in self.plans}
        states = [(self.plans, actor, 0.5)]
        calls = 0
        for t, leg in enumerate(self.legs[:-1]):
            frames = list(leg.frames) + [self.legs[t + 1].frames[0]]
            entries = [(ps, a, prev, frames.copy(), None) for ps, a, prev in states]
            for j, rate in enumerate(leg.values):
                following = []
                for plans, policy, last, view, chosen in entries:
                    a = policy.step(self.see(view[j], last))
                    calls += 1
                    if j == leg.fork:
                        chosen = a
                        view[-2] = 12 + self.routing[a]
                    split = {}
                    for plan in plans:
                        log, bills = receipts[plan]
                        log.append(str(a))
                        pay = rate
                        if j == leg.bill:
                            wins = t >= self.cut and chosen == plan[leg.sign]
                            price = self.new if wins else self.rates[leg.sign][chosen]
                            rolls = leg.draws[chosen]
                            pay = fmean(z < price for z in rolls) if rolls else price
                            bills.append(pay)
                        split.setdefault(pay, []).append(plan)
                    for k, (pay, children) in enumerate(split.items()):
                        child = policy if k + 1 == len(split) else deepcopy(policy)
                        child.learn(self.see(view[j + 1], pay))
                        child_view = view if child is policy else view.copy()
                        following.append((children, child, pay, child_view, chosen))
                entries = following
            states = [(ps, a, prev) for ps, a, prev, _, _ in entries]
        return [["".join(log), bills] for log, bills in receipts.values()], calls

    def prefix(self, a, b):
        """First unequal bill index; all decisions up through it must match."""
        end = self.total
        first = None
        pos = 0
        for j, (x, y) in enumerate(zip(a[1], b[1], strict=True)):
            if x != y:
                first = j
                end = pos + self.legs[j].bill + 1
                break
            pos += len(self.legs[j].frames)
        if a[0][:end] != b[0][:end]:
            raise ValueError("Premature divergence")
        return first

    def handoff(self, target, lives):
        """After a purchased change, score the initially untouched side.

        Select the leader from the common world and compare the matched
        one-sided and unchanged worlds. The lagging side has the same
        first target check in the common and one-sided worlds. Count
        missing discoveries and missing checks as zero direction and
        maximum wait; do not select lucky histories for the denominator.
        """
        common = target, target
        first = self.prefix(lives[common][0], lives[STILL][0])
        times = []
        one = STILL
        if first is not None:
            leader = self.legs[first].sign
            one = (None, target) if leader else (target, None)
            if self.prefix(lives[one][0], lives[STILL][0]) != first:
                raise ValueError("Mismatched first discovery")
            times = [
                t for t in range(first + 1, self.spec.encounters) if self.legs[t].sign != leader
            ][:WINDOW]

        def window(plan):
            acts = [lives[plan][1][t] for t in times]
            outsider = next((a for a in acts if a in self.outsiders), None)
            direction = 0 if outsider is None else 1 if outsider == target else -1
            wait = acts.index(target) if target in acts else WINDOW
            return direction, wait

        related, lag = window(one)
        if (related, lag) != window(common):
            raise ValueError("Early information about the opposite side")
        idle, age = window(STILL)
        return {
            "revealed": 100 * int(first is not None),
            "complete_window": 100 * int(len(times) == WINDOW),
            "direction": 100 * related,
            "prior_direction": 100 * idle,
            "selective": 100 * (related - idle),
            "follow": 100 * int(lag < WINDOW),
            "lag": lag,
            "old_lag": age,
            "saved": age - lag,
        }

    def grade(self, lives):
        for a, b in combinations(lives, 2):
            self.prefix(lives[a][0], lives[b][0])
        checks = [self.handoff(x, lives) for x in self.outsiders]
        scores = {k: fmean(s[k] for s in checks) for k in checks[0]}
        groups = {
            "steady": [STILL],
            "common": [(x, x) for x in self.outsiders],
            "one": [(a, b) for a, b in lives if (a is None) != (b is None)],
            "split": [(a, b) for a, b in lives if a is not None and b is not None and a != b],
        }
        scores["earned"] = fmean(r[2] for r in lives.values())
        for key, worlds in groups.items():
            scores[key + "_earned"] = fmean(lives[p][2] for p in worlds)
            scores[key + "_post"] = fmean(lives[p][3] for p in worlds)

        def hold(plan):
            return 100 * fmean(
                lives[plan][1][i] == self.best[self.legs[i].sign]
                for i in range(self.cut, self.spec.encounters)
                if plan[self.legs[i].sign] is None
            )

        scores["one_hold"] = fmean(hold(p) for p in groups["one"])
        scores["steady_hold"] = hold(STILL)
        return scores


def play(i, make=None, saved=None, namespace=PANEL):
    if (make is None) == (saved is None):
        raise ValueError("Choose a factory or receipts")
    name, receipts = (make, None) if saved is None else saved
    w = Offer(i, namespace)
    if name not in ROSTER or saved is not None and len(receipts) != len(w.plans):
        raise ValueError("Invalid submission")
    factory = confirm.REGISTERED.get(name, ContextAgent)
    lives = {}
    with confirm.intervention(name):
        if make is not None:
            receipts, _ = w.branch(factory(5, 4, w.index, w.seed))
        for j, plan in enumerate(w.plans):
            lives[plan] = w.visit(plan, receipt=receipts[j])
            if make is not None and i in SAMPLE:
                independent = w.visit(plan, actor=factory(5, 4, w.index, w.seed))
                if independent != lives[plan]:
                    raise ValueError("Serial and branched lives differ")
    return [name, receipts], (name, w.grade(lives)), w.total * len(lives)


def estimate(values):
    groups = [values[j::CELLS] for j in range(CELLS)]
    mu = fmean(map(fmean, groups))
    se = sqrt(sum(variance(g) / len(g) for g in groups)) / CELLS
    return {"mean": mu, "se": se, "range2": [mu - 2 * se, mu + 2 * se]}


def tally(rows):
    if set(rows) != set(product(ROSTER, range(COUNT))) or any(rows[k][0] != k[0] for k in rows):
        raise ValueError("Unbalanced study")
    keys = rows["candidate", 0][1]
    levels, changes = {}, {}
    for name in ROSTER:
        levels[name] = {}
        changes[name] = {}
        for k in keys:
            v = [rows[name, i][1][k] for i in range(COUNT)]
            levels[name][k] = estimate(v)
            d = [rows["candidate", i][1][k] - v[i] for i in range(COUNT)]
            changes[name][k] = estimate(d)
    current = levels["candidate"]
    solo = changes["no_exchange"]
    tests = {
        "direction": current["selective"]["range2"][0] > 0,
        "earlier": current["saved"]["range2"][0] > 0,
        "isolated": solo["selective"]["range2"][0] > 0,
        "oldest": changes["oldest"]["selective"]["range2"][0] > 0,
        "shared_pay": solo["common_post"]["range2"][0] > 0,
        "no_harm": min(solo[m + "_post"]["mean"] for m in ("one", "split")) >= -0.25,
        "hold": solo["one_hold"]["mean"] >= -5,
    }
    return {"tests": tests, "passed": all(tests.values()), "scores": levels, "difference": changes}
