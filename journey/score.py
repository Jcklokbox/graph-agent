"""Fixed paired estimates. One unit is a whole family bundle, not a step."""

from math import sqrt
from statistics import fmean, variance

from journey.rivals import FACTORY, PRIMARY, RIVALS
from journey.roads import EXCURSIONS, GUARDS, ROADS, SCENES
from journey.study import CELLS, COUNT, PLACES, fingerprint

COLUMNS = (
    "earned",
    "expected",
    "changed",
    "stable",
    "post_changed",
    "post_stable",
    "experienced",
    "learned",
    "acquire",
    "use",
    "hold",
    "contrast",
    "delay",
    "covered",
    "prompt",
    "witness",
)


def estimate(rows):
    centers = {p: fmean(v) for p, v in rows.items()}
    center = fmean(centers.values())
    se = sqrt(sum(variance(v) / len(v) for v in rows.values())) / len(rows)
    return {
        "mean": center,
        "se": se,
        "range2": [center - 2 * se, center + 2 * se],
        "floor3": center - 3 * se,
        "groups": centers,
    }


def contrast(value):
    return estimate({p: [value(p, i) for i in range(COUNT)] for p in PLACES})


def metric(row, names, key, other=None):
    def chunk(p, i):
        return fmean(row[p, i, s][key] - (other[p, i, s][key] if other else 0) for s in names)

    return contrast(chunk)


def fee(row):
    # Use exactly the same exogenous schedule and uniforms for free and paid.
    out = {k: metric(row, ("toll",), k) for k in ("cheap", "dear", "selectivity")}
    out["free"] = metric(row, ("free",), "selectivity")
    out["effect"] = contrast(
        lambda p, i: row[p, i, "toll"]["selectivity"] - row[p, i, "free"]["selectivity"]
    )
    return out


def group(data, names, columns):
    return {k: {c: metric(v, names, c) for c in columns} for k, v in data.items()}


def compare(data, names, columns):
    return {
        k: {c: metric(data[PRIMARY], names, c, v) for c in columns}
        for k, v in data.items()
        if k != PRIMARY
    }


def analyze(data):
    if set(data) != set(FACTORY):
        raise ValueError("Incomplete policy list")
    expected = {(p, i, s) for p in PLACES for i in range(COUNT) for s in CELLS}
    if any(set(row) != expected for row in data.values()):
        raise ValueError("Wrong cohort, missing case or unknown scene")
    tours = group(data, EXCURSIONS, COLUMNS)
    deltas = compare(data, EXCURSIONS, COLUMNS)
    price = {k: fee(v) for k, v in data.items()}
    short = ("earned", "expected", "post_changed", "post_stable", "hold", "use")
    scenes = {s: group(data, (s,), short) for s in SCENES}
    best = max(RIVALS, key=lambda k: tours[k]["earned"]["mean"])
    oracle = {s: max(RIVALS, key=lambda k: scenes[s][k]["earned"]["mean"]) for s in EXCURSIONS}

    def misses(predicate):
        return [k for k in RIVALS if not predicate(deltas[k])]

    obstacles = {
        "every_cohort": misses(lambda d: min(d["earned"]["groups"].values()) > 0),
        "paired_margin": misses(lambda d: d["earned"]["floor3"] > 0),
        "means": misses(lambda d: min(d["expected"]["mean"], d["post_changed"]["mean"]) > 0),
        "stable": misses(lambda d: min(d["stable"]["floor3"], d["post_stable"]["floor3"]) > -1),
    }
    control = deltas["no-link"]["earned"]["range2"][0] > 0
    clock = deltas["no-clock"]["earned"]["range2"][0] > 0
    timing = price[PRIMARY]["effect"]["range2"][0] > 0
    exemplars = all(deltas[k]["witness"]["range2"][0] > 0 for k in ("parent", best))
    passes = not any(obstacles.values())
    steps = 2 * COUNT * sum(t.horizon for t in PLACES.values())
    return {
        "fingerprint": fingerprint(),
        "counts": {
            "bundles": len(PLACES) * COUNT,
            "main_pairs_per_policy": len(PLACES) * COUNT * len(EXCURSIONS),
            "main_actions_per_policy": steps * len(EXCURSIONS),
            "actions_with_controls_per_policy": steps * len(CELLS),
            "all_actions": steps * len(CELLS) * len(FACTORY),
        },
        "tests": {
            "best_fixed": best,
            "failed_against": obstacles,
            "paid_route": passes,
            "links": control,
            "clock": clock,
            "selective": timing,
            "witness": exemplars,
            "full_extension": passes and control and clock and timing and exemplars,
        },
        "main": tours,
        "deltas": deltas,
        "prices": price,
        "challenge": {
            "specialists": oracle,
            "mean": fmean(scenes[s][k]["earned"]["mean"] for s, k in oracle.items()),
        },
        "roads": group(data, ROADS, short),
        "guards": group(data, GUARDS, short),
        "scenes": scenes,
    }
