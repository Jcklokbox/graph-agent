"""Did an earlier distinction truly return? Four matched worlds, one hidden fork."""

from functools import partial
from hashlib import sha256
from itertools import combinations
from math import sqrt
from pathlib import Path
from random import Random
from statistics import fmean, variance

from context import peer
from context.agent import ContextAgent
from context.table import Notebook
from journey.linked import LinkedAgent
from occasion.field import Field, Region
from occasion.notebook import Prefix
from occasion.supported import SupportedAgent

PANEL = "checks:context:cycle:1"
EXTRA = (Path(peer.__file__),)
ROSTER = {
    "candidate": peer.Peer,
    "no_exchange": partial(peer.Peer, exchange=False),
    "meter": partial(ContextAgent, scale=True),
    "supported": SupportedAgent,
    "linked": LinkedAgent,
    "notebook": Notebook,
    "prefix": Prefix,
}
BRANCHES = ("steady", "stay", "return", "invert")
MICRO = ("clean", "silent")
MODES = ("early", "destination")
CELLS = len(MICRO) * len(MODES)
COUNT = CELLS * 10
SAMPLE = tuple(range(CELLS))


class Cycle(Field):
    """Reuse the sensor and travel calendar. Keep all labels here, never in the agent."""

    def __init__(self, i, namespace=PANEL):
        def stream(key):
            label = f"{namespace}:{i}:{key}"
            return Random(int.from_bytes(sha256(label.encode()).digest(), "big"))

        self.mode = MODES[i % len(MODES)]
        self.initial = MICRO[i // len(MODES) % len(MICRO)]
        cuts = stream("cuts")
        a, b, c = cuts.randint(94, 128), cuts.randint(94, 128), cuts.randint(118, 156)
        self.windows = (range(a), range(a, a + b), range(a + b, a + b + c))
        self.spec = Region(2, a + b + c, 0, 2, (1, 3), (1, 3), False)
        self.seed = stream("actor").getrandbits(32)
        self.index = stream("pay").randrange(5)
        self.frames = stream("map").sample([tuple(map(int, format(j, "04b"))) for j in range(16)], 16)
        self.routing = stream("road").sample(range(2), 2)
        self.primary = stream("command").randrange(2)
        self.anchor = stream("cue").randrange(2)
        self.legs = tuple(self.schedule(stream("path"), stream("draws")))
        self.total = sum(len(z.frames) for z in self.legs[:-1])

    def due(self, branch, t):
        """For the evaluator only. Return prices in the actual shuffled action order."""
        other = self.legs[t].sign != self.anchor
        if self.initial == "clean":
            x, y = 0.65, 0.15
        else:
            x, y = 0.60, 0.20
        if other:
            if branch == "steady" or t in self.windows[0]:
                x, y = y, x
            elif self.initial == "silent":
                x, y = 0.75, 0.60
        if t in self.windows[2] and ((branch == "return" and other) or (branch == "invert" and not other)):
            y = 0.95
        return (y, x) if self.primary else (x, y)

    def visit(self, branch, actor=None, tape=None):
        """A separate first-person life. At payment the actor has already committed."""
        if (actor is None) == (tape is None):
            raise ValueError("Choose one source of actions")
        log, bills, selected, income = [], [], [], []
        old = 0.5
        for t, leg in enumerate(self.legs[:-1]):
            frames = list(leg.frames) + [self.legs[t + 1].frames[0]]
            paid = 0.0
            for j, rate in enumerate(leg.values):
                a = actor.step(self.see(frames[j], old)) if actor is not None else int(tape[0][len(log)])
                if a not in (0, 1):
                    raise ValueError("Unexpected action")
                log.append(str(a))
                if j == leg.fork:
                    selected.append(a)
                    frames[-2] = 12 + self.routing[a]
                if j == leg.bill:
                    rate = self.due(branch, t)[selected[-1]]
                    bills.append(rate)
                paid += rate
                old = rate
                if actor is not None:
                    actor.learn(self.see(frames[j + 1], old))
            income.append(paid)
        actual = ["".join(log), bills]
        if tape is not None and actual != tape:
            raise ValueError("Inconsistent action or bill")
        return actual, selected, income

    def check_prefix(self, left, right):
        """No action divergence until after the first distinguishable payment."""
        cutoff = self.total
        offset = 0
        for j, (a, b) in enumerate(zip(left[1], right[1], strict=True)):
            if a != b:
                cutoff = offset + self.legs[j].bill + 1
                break
            offset += len(self.legs[j].frames)
        if left[0][:cutoff] != right[0][:cutoff]:
            raise ValueError("Pre-payment divergence")

    def grade(self, selected, income):
        result = {}
        complete = True
        for b in BRANCHES:
            success = []
            for phase, ticks in enumerate(self.windows):
                tail = []
                for other in (False, True):
                    times = [t for t in ticks if (self.legs[t].sign != self.anchor) == other]
                    if len(times) < 12:
                        raise ValueError("Insufficient visits to estimate a twelve-visit tail")
                    payments = self.due(b, times[0])
                    correct = [selected[b][t] == int(payments[1] > payments[0]) for t in times]
                    tail.append(sum(correct[-12:]))
                    report = None
                    if phase == 1 and b == "stay" and other:
                        report = "merge"
                    elif phase == 2 and b in ("return", "invert") and other == (b == "return"):
                        report = b
                    if report:
                        skip = next((j for j, ok in enumerate(correct) if ok), len(correct))
                        result[report + "_delay"] = skip
                        result[report + "_first"] = 100 * fmean(correct[:12])
                        result[report + "_last"] = 100 * fmean(correct[-12:])
                        result[report + "_use"] = 100 * fmean(correct)
                        twin = "stay" if phase == 2 else "steady"
                        wanted = int(payments[1] > payments[0])
                        result[report + "_effect"] = 100 * (
                            fmean(correct) - fmean(selected[twin][t] == wanted for t in times)
                        )
                        result[report + "_learn_delay"] = (
                            0 if self.initial == "clean" and phase == 1 else skip
                        )
                        result[report + "_lost_after"] = abs(payments[0] - payments[1]) * sum(
                            not x for x in correct[skip + 1 :]
                        )
                    if phase == 2 and b in ("return", "invert") and other != (b == "return"):
                        result[b + "_preserve"] = 100 * fmean(correct)
                        result[b + "_false"] = 100 * (
                            fmean(correct)
                            - fmean(selected["stay"][t] == int(payments[1] > payments[0]) for t in times)
                        )
                success.append(min(tail) >= 8)
            result[b + "_chain"] = 100 * int(all(success))
            if b == "steady":
                result["formed"] = 100 * int(success[0])
            if b == "stay":
                result["merged"] = 100 * int(success[1])
            result[b + "_tail"] = 100 * int(success[2])
            complete &= all(success)
            final = self.windows[-1]
            result[b + "_income"] = 100 * sum(income[b]) / self.total
            result[b + "_post"] = (
                100 * sum(income[b][t] for t in final) / sum(len(self.legs[t].frames) for t in final)
            )
        result["whole"] = 100 * int(complete)
        result["earned"] = fmean(result[k + "_income"] for k in BRANCHES)
        return result


def play(i, make=None, saved=None, namespace=PANEL):
    if (make is None) == (saved is None):
        raise ValueError("Specify a factory or receipts")
    if saved is not None and set(saved) != set(BRANCHES):
        raise ValueError("Missing or extra branches")
    world = Cycle(i, namespace)
    tapes, selected, income = {}, {}, {}
    for branch in BRANCHES:
        actor = make(5, 2, world.index, world.seed) if make is not None else None
        tape = None if saved is None else saved[branch]
        tapes[branch], selected[branch], income[branch] = world.visit(branch, actor, tape)
    for left, right in combinations(BRANCHES, 2):
        world.check_prefix(tapes[left], tapes[right])
    return tapes, world.grade(selected, income), world.total * len(BRANCHES)


def estimate(levels):
    mu = fmean(levels)
    # The four cells are interleaved within the full cohort.
    blocks = [levels[c::CELLS] for c in range(CELLS)]
    se = sqrt(sum(variance(v) / len(v) for v in blocks)) / CELLS
    return {"mean": mu, "se": se, "range2": [mu - 2 * se, mu + 2 * se]}


def tally(rows):
    if set(rows) != {(name, i) for name in ROSTER for i in range(COUNT)}:
        raise ValueError("Unbalanced study")
    fields = rows["meter", 0].keys()

    def series(n, k):
        return [rows[n, i][k] for i in range(COUNT)]

    scores = {n: {k: estimate(series(n, k)) for k in fields} for n in ROSTER}
    changes = {
        n: {
            k: estimate([a - b for a, b in zip(series("candidate", k), series(n, k), strict=True)])
            for k in fields
        }
        for n in ROSTER
        if n != "candidate"
    }
    cuts = {"clean": (0, 1), "silent": (2, 3), "early": (0, 2), "destination": (1, 3)}
    by_arm = {
        group: {
            n: {k: fmean(x for j, x in enumerate(series(n, k)) if j % CELLS in cells) for k in fields}
            for n in ROSTER
        }
        for group, cells in cuts.items()
    }
    candidate = scores["candidate"]
    against = changes["supported"]
    meter = changes["meter"]
    reversals = ("return", "invert")
    tests = {
        "whole": min(by_arm[g]["candidate"]["whole"] for g in MICRO) >= 80,
        "selective": min(candidate[b + "_effect"]["mean"] for b in reversals) > 40
        and max(abs(candidate[b + "_false"]["mean"]) for b in reversals) < 10,
        "steady": min(against[b + "_income"]["mean"] for b in ("steady", "stay")) >= -0.25
        and min(against[b + "_chain"]["mean"] for b in ("steady", "stay")) >= -5,
        "return": meter["return_delay"]["mean"] <= -5 and against["return_delay"]["mean"] <= 2,
        "keep_speed": meter["merge_delay"]["mean"] <= 2 and meter["invert_delay"]["mean"] <= 5,
        "net": min(changes[n]["earned"]["mean"] for n in ("notebook", "prefix", "supported")) >= -0.25,
    }
    controls = {
        "gain:" + n: changes[n]["earned"]["range2"][0] > 0
        for n in ("notebook", "prefix", "supported", "meter")
    }
    return {
        "scores": scores,
        "difference": changes,
        "by_arm": by_arm,
        "tests": tests,
        "controls": controls,
        "passed": all(tests.values()),
    }
