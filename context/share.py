"""Balanced silent mergers and third-best challengers. Frozen before draws."""

from functools import partial
from math import isclose, sqrt
from random import Random
from statistics import fmean, variance

from context.agent import ContextAgent
from context.table import Notebook
from journey.linked import LinkedAgent
from occasion.field import DYNAMIC, REGIONS, Field, Region
from occasion.notebook import Prefix
from occasion.supported import SupportedAgent

# Each independent calendar has *both* changed twins, one stable twin.
# Whole calendar, not each paid step, is the unit of comparison.
PANEL = "checks:context:share:1"
ROSTER = {
    "meter": partial(ContextAgent, scale=True),
    "supported": SupportedAgent,
    "linked": LinkedAgent,
    "notebook": Notebook,
    "prefix": Prefix,
    "plain": ContextAgent,
    "no_pressure": partial(ContextAgent, scale=True, borrowing=False),
    "no_renewal": partial(ContextAgent, scale=True, renewal=False),
}
REPEATS = 4
SAMPLE = (0, 9, 18, 7)
CELLS = 3 * 2 * len(DYNAMIC)
COUNT = REPEATS * CELLS
CASES = ("shared", "separate")


def fixture(i, namespace=PANEL):
    """New seeds; do not mutate the regression harness's registered regions."""
    if not 0 <= i < COUNT:
        raise ValueError("Unregistered calendar")
    cell = i % CELLS
    profile, length = divmod(cell // len(DYNAMIC), 2)
    rng = Random(f"{namespace}:length:{i}")
    turns = rng.randint(170, 205) if length else rng.randint(100, 130)
    name = f"share-{profile}-{length}"
    if name in REGIONS:
        raise RuntimeError("Shared harness state")
    REGIONS[name] = Region(3, turns, (0, 3, 2)[profile], 2 + i // CELLS % 2, (1, 3), (1, 3), profile == 1)
    try:
        return Field(name, i, DYNAMIC[i % len(DYNAMIC)], namespace=namespace)
    finally:
        del REGIONS[name]


def play(i, make=None, saved=None, namespace=PANEL):
    if (make is None) == (saved is None):
        raise ValueError("Specify a factory or receipts")
    world = fixture(i, namespace)
    if saved is not None and len(saved) != 3:
        raise ValueError("Wrong number of receipts")
    steady = world.life(False, build=make, saved=saved[0] if saved else None)[0]
    tapes = [steady]
    after = [t for t, leg in enumerate(world.legs[:-1]) if t >= world.cut and leg.sign == world.affected]
    rows = {}
    for case in CASES:
        if case == "shared":
            world.target = world.best[1 - world.affected]
        else:
            world.target = next(a for a in range(world.spec.actions) if a not in world.best)
        live, choices, _ = world.life(True, build=make, saved=saved[len(tapes)] if saved else None)
        tapes.append(live)
        # Recount by the existing verifier, including equality of the action
        # prefix through the first different PAID result (not just the check).
        _, score = world.pair(saved=[steady, live])
        delay = score["delay"]
        costs = [
            0.0 if choices[t] == world.target else world.new - world.rates[world.affected][choices[t]]
            for t in after
        ]
        before, later = sum(costs[:delay]), sum(costs[delay + 1 :])
        if not isclose(before + later, sum(costs)) or any(x <= 0 for x in costs[:delay]):
            raise ValueError("Inconsistent delay decomposition")
        rows[case] = {
            "earned": score["earned"],
            "expected": score["expected"],
            "stable": score["stable_post"],
            "changed": score["improved_post"],
            "delay": delay,
            "use": score["post_use"],
            "preserve": score["other_hold"],
            "chain": score["joint"],
            "missed": 100 * int(delay == len(after)),
            "before": before,
            "after": later,
            "first": 100 * fmean(choices[t] == world.target for t in after[:12]),
        }
    return tapes, rows, world.total * 3


def estimate(values):
    """Within-cell variance, then equally weighted means across cells."""
    cells = [values[k::CELLS] for k in range(CELLS)]
    mu = fmean(map(fmean, cells))
    se = sqrt(sum(variance(cell) / len(cell) for cell in cells)) / CELLS
    return {"mean": mu, "se": se, "range2": [mu - 2 * se, mu + 2 * se]}


def tally(rows):
    if set(rows) != {(name, i) for name in ROSTER for i in range(COUNT)}:
        raise ValueError("Unbalanced study")
    levels, changes, details = {}, {}, {}
    for case in CASES:
        keys = rows["meter", 0][case]
        series = {name: {k: [rows[name, i][case][k] for i in range(COUNT)] for k in keys} for name in ROSTER}
        levels[case] = {n: {k: estimate(v) for k, v in data.items()} for n, data in series.items()}
        changes[case] = {
            n: {
                k: estimate([x - y for x, y in zip(series["meter"][k], v, strict=True)])
                for k, v in data.items()
            }
            for n, data in series.items()
            if n != "meter"
        }
        cuts = {
            "short": lambda i: (i // 4) % 2 == 0,
            "long": lambda i: (i // 4) % 2 == 1,
            **{name: lambda i, d=d: i % 4 == d for d, name in enumerate(DYNAMIC)},
            **{name: lambda i, z=z: i // 8 % 3 == z for z, name in enumerate(("graded", "thirds", "halves"))},
        }
        details[case] = {
            c: {
                n: {k: fmean(x for i, x in enumerate(v) if cond(i)) for k, v in data.items()}
                for n, data in series.items()
            }
            for c, cond in cuts.items()
        }
    same, other = changes["shared"], changes["separate"]
    primary = {
        "earlier": same["supported"]["delay"]["mean"] <= -2,
        "after_shift": same["supported"]["changed"]["mean"] > 0,
        "linked_tolerance": same["linked"]["changed"]["mean"] >= -0.25,
        "different_choice": other["supported"]["changed"]["mean"] >= -0.25,
        "other_held": other["supported"]["preserve"]["mean"] >= -5,
        "stable": same["supported"]["stable"]["mean"] >= -0.5,
    }
    # Keep practical margins and mechanistic evidence separate.
    controls = {
        "pressure": same["no_pressure"]["delay"]["range2"][1] < 0,
        "renewal": same["no_renewal"]["after"]["range2"][1] < 0,
        "lifetime": min(ch["supported"]["earned"]["range2"][0] for ch in [same, other]) > 0,
        "route_vs_books": min(
            ch[n]["earned"]["range2"][0] for ch in [same, other] for n in ["notebook", "prefix"]
        )
        > 0,
    }
    return {
        "scores": levels,
        "difference": changes,
        "by_arm": details,
        "tests": primary,
        "controls": controls,
        "passed": all(primary.values()),
    }
