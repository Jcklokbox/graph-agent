"""One installed policy on all original services, with their original prices.

Use one fresh run per registration. The legacy scorer assigns the candidate slot
the label "supported": remap labels in both directions, never change any scores.
"""

from itertools import product
from math import sqrt
from pathlib import Path
from statistics import fmean, variance
from unittest.mock import patch

from graph_agent import _bills, routes

from journey import town
from occasion import holdout, relay
from occasion.study import estimate
from revisit import lives

PANEL = "checks:context:transfer:3"
FIRST = 260
EXTRA = (Path(routes.__file__), Path(_bills.__file__))
AGENTS = {**holdout.ROSTER, "candidate": routes.ContextAgent}
ROSTER = {name: name for name in AGENTS}
INPUTS = list(product(relay.REGIONS, range(holdout.COUNT)))
COUNT = len(INPUTS)
SAMPLE = tuple(i for i, (_, j) in enumerate(INPUTS) if not j)


def play(i, make=None, saved=None):
    if (make is None) == (saved is None):
        raise ValueError("Choose a factory or receipts")
    name, tape = (make, None) if saved is None else saved
    area, j = INPUTS[i]
    if name not in AGENTS:
        raise ValueError("Unexpected method")
    # Only the single worker sees this temporary registry entry, both
    # when counting aged receipts and when generating new decisions.
    admitted = name not in relay.METHODS
    if admitted:
        relay.METHODS[name] = AGENTS[name]
    try:
        # Only tape() uses N and only as an input range guard (0..63).
        # Admit the preregistered indices; never transform the RNG keys.
        with patch.object(lives, "N", FIRST + holdout.COUNT):
            tape, scores, turns = relay.bundles(area, FIRST + j, name, tape)
    finally:
        if admitted:
            del relay.METHODS[name]
    return [name, tape], (name, scores), turns


def tally(rows):
    if set(rows) != set(product(ROSTER, range(COUNT))):
        raise ValueError("Incomplete panel")
    data = {}
    for (name, i), (tag, scores) in rows.items():
        if tag != name:
            raise ValueError("Switched method")
        area, j = INPUTS[i]
        data[area, j, name] = scores

    def apply(current, comparators):
        # Keep the original five adversaries, including Crossing.
        submitted = {
            (p, j, "supported" if h == current else h): s
            for (p, j, h), s in data.items()
            if h == current or h in comparators
        }
        report = holdout.repeat_protocol(submitted)
        for label in ("scores", "cases"):
            for metrics in report[label].values():
                metrics[current] = metrics.pop("supported")
        return report

    result = apply("candidate", relay.METHODS)
    previous = apply("supported", relay.METHODS)
    result["reference_tests"] = previous["tests"]
    for group, methods in result["scores"].items():
        methods["supported"] = previous["scores"][group]["supported"]
        delta = result["difference"][group]["supported"] = {}
        for field in methods["candidate"]:

            def score(p, j, name, group=group, field=field):
                profile = data[p, j, name]

                def avg(tasks):
                    return fmean(profile[k][field] for k in tasks)

                if group == "all":
                    street = fmean(avg(g) for g in town.GROUPS.values())
                    return fmean((avg(lives.TASKS), street, avg(relay.DYNAMIC)))
                return avg(relay.GROUPS[group])

            pair = estimate(lambda p, j: score(p, j, "candidate") - score(p, j, "supported"))
            delta[field] = pair
            absolute = methods["candidate"][field]["mean"] - methods["supported"][field]["mean"]
            if abs(absolute - pair["mean"]) > 1e-10:
                raise ValueError("Changed weights")
    for group, methods in result["cases"].items():
        methods["supported"] = previous["cases"][group]["supported"]
    result["lamp_detail"] = by_choice(data)
    return result


def by_choice(data):
    """Report unequal difficulty separately, without changing primary weights."""
    fields = ("earned", "post_changed", "delay", "other_hold", "joint")
    # Ask the generator itself which choice is now optimal, off-policy
    # for the evaluator only. This never changes the action tape.
    selected = {}
    for p, j in INPUTS:
        w = relay.Field(p, FIRST + j, relay.DYNAMIC[0], namespace="crossing-transfer:1")
        selected[p, j] = "shared" if w.target == w.best[1 - w.affected] else "separate"
    groups = {}
    for typ in ("shared", "separate"):
        subset = [k for k in INPUTS if selected[k] == typ]
        parts = {p: [j for q, j in subset if p == q] for p in relay.REGIONS}
        parts = {p: j for p, j in parts.items() if j}

        def paired(name, k, parts=parts, subset=subset):
            # Weight each actual bundle in the subset equally; keep
            # within-stratum uncertainty instead of treating ticks as data.
            lines = {}
            for p, indices in parts.items():
                lines[p] = [
                    fmean(
                        data[p, j, "candidate"][task][k] - data[p, j, name][task][k] for task in relay.DYNAMIC
                    )
                    for j in indices
                ]
            mean = fmean(v for a in lines.values() for v in a)
            se = sqrt(sum(variance(a) * len(a) for a in lines.values())) / len(subset)
            return {"mean": mean, "se": se, "range2": [mean - 2 * se, mean + 2 * se]}

        groups[typ] = {
            "count": len(subset),
            "delta": {
                name: {field: paired(name, field) for field in fields}
                for name in ROSTER
                if name != "candidate"
            },
        }
    return groups
