"""Equal paths, equal costs, different moments of payment.

A second question from the exposed transfer witness: how much of a win
really needs a graph, if a table can accumulate pay between recurrences?
This panel is independent of the historical 13 checks.
"""

from collections import deque
from hashlib import sha256
from itertools import combinations, product
from math import sqrt
from random import Random
from statistics import fmean, variance
from unittest.mock import patch

from graph_agent import routes
from graph_agent.revisit import _Claim, _ties

from context import cross
from context.table import Notebook
from occasion.supported import SupportedAgent

PANEL = "checks:context:settlement:2"
EXTRA = cross.EXTRA
MODES = ("start", "enter", "exit")
GRADES = ("clear", "rough")
WORLDS = ("steady", "better", "flash")
COUNT = 16
SAMPLE = (0, 1)


class Till:
    """One running total per recurring observation, no preferred landmarks.

    The next occurrence closes the bill. Clip its excess over neutral
    to one observation. This is especially effective when all en-route
    receipts are neutral, though nothing tells the table when they are.
    """

    def __init__(self, d, n, v, seed):
        self.rows = {}
        self.v, self.n, self.rng = v, n, Random(seed)
        self.trail = deque(maxlen=32)

    def step(self, x):
        key = x[: self.v] + x[self.v + 1 :]
        if key not in self.rows:
            self.rows[key] = _Claim(self.n)
        row = self.rows[key]
        path = routes.suffix(self.trail, key)
        if path:
            bill = 0.5 + sum(y - 0.5 for _, _, y in path)
            row.visit(path[0][1], max(0.0, min(1.0, bill)), 0.95)
        scores = [row.rate(a) + 0.04 * sqrt(k) for a, k in enumerate(row.missed)]
        ties = _ties(scores)
        a = ties[0] if len(ties) == 1 else self.rng.choice(ties)
        self.pending = key, a
        return a

    def learn(self, y):
        self.trail.append((*self.pending, y[self.v]))


def separate(readings, keys):
    """Same controller, but estimate the meter separately per destination."""
    return {k: readings[k].row.estimate(0) for k in keys}


ROSTER = {
    "candidate": routes.ContextAgent,
    "separate": separate,
    "supported": SupportedAgent,
    "notebook": Notebook,
    "till": Till,
}


class Road:
    def __init__(self, i, namespace=PANEL):
        def stream(topic):
            return Random(sha256(f"{namespace}|{i}|{topic}".encode()).digest())

        self.index = stream("bill").randrange(4)
        self.seed = stream("actor").getrandbits(64)
        self.alt = stream("sides").randrange(2)
        self.cut = stream("change").randint(104, 150)
        self.names = stream("frames").sample([tuple(map(int, format(z, "03b"))) for z in range(8)], 5)
        rng = stream("length")
        self.paths = [(rng.randint(1, 4), rng.randint(0, 3)) for _ in range(384)]
        noise = stream("noise")
        self.rough = [0.95 if noise.random() < 0.80 / 0.95 else 0.0 for _ in self.paths]
        self.total = sum(w + z + 2 for w, z in self.paths)

    def see(self, key, pay):
        x = self.names[key]
        return x[: self.index] + (pay,) + x[self.index :]

    def walk(self, mode, grade, world, make=None, saved=None):
        if (make is None) == (saved is None):
            raise ValueError("Choose one source of decisions")
        actor = make(4, 2, self.index, self.seed) if make is not None else None
        x = self.see(0, 0.5)
        actions, receipt, choices, bills = [], [], [], []
        used = False

        def buy(frame):
            if actor is not None:
                return actor.step(frame)
            code = saved[0][len(actions)]
            if code not in ("0", "1"):
                raise ValueError("Not a binary command")
            return int(code)

        for t, (before, after) in enumerate(self.paths):
            a = buy(x)
            improved = a == self.alt and t >= self.cut
            due = 0.15 if grade == "clear" else self.rough[t]
            if improved:
                if world == "better" or (world == "flash" and not used):
                    due = 0.95
                used = True
            if a != self.alt:
                due = 0.85
            bills.append(due)
            choices.append(a == self.alt)
            # Each frame is the arrival after a paid action. At enter,
            # the decision changes the successor. At exit, pay one later.
            trip = [1] * before + [3 + a] + [2] * after + [0]
            slot = {"start": 0, "enter": before, "exit": before + 1}[mode]
            for j, label in enumerate(trip):
                if j:
                    a = buy(x)
                actions.append(str(a))
                pay = due if j == slot else 0.5
                receipt.append(pay)
                x = self.see(label, pay)
                if actor is not None:
                    actor.learn(x)
        tape = ["".join(actions), bills]
        if self.total != len(receipt) or saved is not None and tape != saved:
            raise ValueError("Mismatched command or payment")
        post = choices[self.cut :]
        first = next((k for k, x in enumerate(post) if x), len(post))
        correct = post if world == "better" else [not x for x in post]
        return (
            tape,
            receipt,
            {
                "earned": 100 * fmean(receipt),
                "post": sum(post),
                "usage": 100 * fmean(post),
                "delay": first,
                "after": sum(not x for x in correct[first + 1 :]),
                "tail": sum(correct[-12:]),
                "held": 100 * int(sum(correct[-12:]) >= 8),
            },
        )

    def run(self, make, saved):
        tapes, stats = {}, {}
        for timing, grade in product(MODES, GRADES):
            history = []
            for world in WORLDS:
                name = f"{timing}/{grade}/{world}"
                tape, actual, row = self.walk(
                    timing, grade, world, make, saved[name] if saved is not None else None
                )
                history.append((tape[0], actual))
                tapes[name], stats[name] = tape, row
            for (a, y), (b, z) in combinations(history, 2):
                prefix = next(
                    (k + 1 for k, (u, v) in enumerate(zip(y, z, strict=True)) if u != v), self.total
                )
                if a[:prefix] != b[:prefix]:
                    raise ValueError("Actions differ before the first distinguishable payment")
        if saved is not None and saved.keys() != tapes.keys():
            raise ValueError("Extra world")
        return tapes, stats, len(tapes) * self.total


def play(i, make=None, saved=None, namespace=PANEL):
    road = Road(i, namespace)
    if make is separate:
        # Worker-local, restored on return. No change to a purchased bill.
        with patch.object(routes, "calibrate", separate):
            return road.run(routes.ContextAgent, None)
    return road.run(make, saved)


def estimate(values):
    mu = fmean(values)
    se = sqrt(variance(values) / len(values))
    return {"mean": mu, "se": se, "range2": [mu - 2 * se, mu + 2 * se]}


def tally(rows):
    if set(rows) != set(product(ROSTER, range(COUNT))):
        raise ValueError("Unbalanced study")
    levels, deltas = {}, {}
    for case, fields in rows["candidate", 0].items():
        series = {n: {k: [rows[n, i][case][k] for i in range(COUNT)] for k in fields} for n in ROSTER}
        levels[case] = {n: {k: estimate(v) for k, v in info.items()} for n, info in series.items()}
        deltas[case] = {
            n: {
                k: estimate([a - b for a, b in zip(series["candidate"][k], v, strict=True)])
                for k, v in info.items()
            }
            for n, info in series.items()
            if n != "candidate"
        }
    delayed = [f"{t}/clear/better" for t in ("enter", "exit")]
    safety = [f"{t}/{g}/{w}" for t, g, w in product(MODES, GRADES, ("steady", "flash"))]
    checks = {
        "late": min(v["candidate"]["tail"]["mean"] for k, v in levels.items() if "/clear/" in k) >= 8,
        "used": min(levels[k]["candidate"]["usage"]["mean"] for k in delayed) >= 200 / 3,
        "improved": min(deltas[k]["supported"]["post"]["mean"] for k in delayed) > 0,
        "steady_and_flash": min(deltas[k]["supported"]["earned"]["mean"] for k in safety) >= -0.25,
        "noise": min(deltas[k]["separate"]["earned"]["mean"] for k in safety if "/rough/" in k) >= -0.25,
    }
    controls = {
        n: min(deltas[k][n]["earned"]["range2"][0] for k in delayed) > 0 for n in ROSTER if n != "candidate"
    }
    return {
        "scores": levels,
        "difference": deltas,
        "tests": checks,
        "passed": all(checks.values()),
        "controls": controls,
    }
