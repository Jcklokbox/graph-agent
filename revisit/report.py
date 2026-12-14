"""One fixed readout. Read the compact action and reward ledger, not saved scores."""

import json
from math import sqrt
from statistics import fmean, variance

from revisit.lives import SETS, TASKS, N
from revisit.track import ACTORS, BOOKS, OLD, RIVALS, checked, lock


def estimate(rows):
    """Three independent strata; one observation = one matched bundle."""
    means = {k: fmean(sample) for k, sample in rows.items()}
    center = fmean(means.values())
    error = sqrt(sum(variance(sample) / len(sample) for sample in rows.values())) / len(rows)
    return {
        "mean": center,
        "se": error,
        "ci95": [center - 2 * error, center + 2 * error],
        "floor": center - 3.5 * error,
        "cohorts": means,
    }


def measure(table, column, other=None, families=TASKS):
    def delta(s, i, f):
        at = (s, i, f)
        return table[at][column] - (0 if other is None else other[at][column])

    return estimate({s: [fmean(delta(s, i, f) for f in families) for i in range(N)] for s in SETS})


def rates(table):
    scores = {k: measure(table, k) for k in table[next(iter(SETS)), 0, "plain"]}
    totals = scores["earned"]["cohorts"]
    scores["pooled"] = sum(totals[s] * spec.length for s, spec in SETS.items()) / sum(
        x.length for x in SETS.values()
    )
    return scores


def analyze(data):
    subjects = {k: rates(v) for k, v in data.items()}
    actor = data["revisit"]
    cuts = {}
    for key, other in data.items():
        if key == "revisit":
            continue
        d = {
            c: measure(actor, c, other)
            for c in (
                "earned",
                "changed",
                "steady",
                "setup",
                "post_changed",
                "post_steady",
                "contrast",
                "dividend",
                "timely",
            )
        }
        d["current_only"] = measure(actor, "earned", other, TASKS[:6])
        d["family"] = {family: measure(actor, "earned", other, (family,)) for family in TASKS}
        cuts[key] = d

    scenarios = {}
    for f in TASKS:
        scenarios[f] = {
            name: {
                c: fmean(r[c] for (_, _, kind), r in table.items() if kind == f)
                for c in table[next(iter(SETS)), 0, f]
            }
            for name, table in data.items()
        }

    # The registered comparison is against every fixed rival. Not best-of-case.
    checks = {
        "margin": all(cuts[k]["earned"]["mean"] >= 0.5 for k in RIVALS),
        "lower": all(cuts[k]["earned"]["floor"] > 0 for k in RIVALS),
        "replication": all(min(cuts[k]["earned"]["cohorts"].values()) > 0 for k in RIVALS),
        "after_improvement": all(cuts[k]["post_changed"]["mean"] > 0 for k in RIVALS),
        "steady": all(cuts[k]["steady"]["floor"] > -1 for k in RIVALS),
        "after_steady": all(cuts[k]["post_steady"]["floor"] > -1 for k in RIVALS),
    }
    plain, release = (scenarios[k]["revisit"] for k in ("plain", "return"))
    select = measure(actor, "selection", families=("tariff",))
    behavior = {
        "acquire": plain["acquisition"] >= 70 and plain["hold"] >= 75,
        "use": plain["use"] >= 60 and plain["contrast"] >= 40,
        "prompt": plain["on_time"] >= 60,
        "selective": select["mean"] >= 5 and select["ci95"][0] > 0,
        "sequence": min(release[k] for k in ("acquisition", "hold", "use")) >= 70,
        "clock": min(cuts["no-clock"][k]["mean"] for k in ("post_changed", "contrast")) > 0,
    }
    return {
        "source": lock(),
        "decisions_per_actor": sum(x.length for x in SETS.values()) * N * len(TASKS) * 2,
        "passed": all(checks.values()) and all(behavior.values()),
        "criteria": checks,
        "behavior": behavior,
        "price": select,
        "scores": subjects,
        "differences": cuts,
        "families": scenarios,
    }


def display(result):
    print("Revisit 1.0:", "PASS" if result["passed"] else "NOT PASSED")
    print("Paid choices per actor:", result["decisions_per_actor"])
    print("                both  unchanged  improved    " + "   ".join(SETS))
    for group in (("revisit",), OLD, BOOKS):
        for key in sorted(group, key=lambda k: -result["scores"][k]["earned"]["mean"]):
            s = result["scores"][key]
            print(
                f"{key:14}",
                *(f"{s[k]['mean']:7.3f}" for k in ("earned", "steady", "changed")),
                " ",
                *(f"{v:7.3f}" for v in s["earned"]["cohorts"].values()),
            )
    for section in ("criteria", "behavior"):
        failures = [k for k, ok in result[section].items() if not ok]
        print(section, "failed: " + ", ".join(failures) if failures else "passed")
    for group in (OLD, BOOKS):
        nearest = max(group, key=lambda k: result["scores"][k]["earned"]["mean"])
        diff = result["differences"][nearest]
        a = diff["earned"]
        print(
            f"vs {nearest}: {a['mean']:+.3f} [approx. 95% {a['ci95'][0]:+.3f},{a['ci95'][1]:+.3f}]"
            f"; current-frame tasks {diff['current_only']['mean']:+.3f}; "
            f"after improvement {diff['post_changed']['mean']:+.3f}; post-steady {diff['post_steady']['mean']:+.3f}"
        )
    print(
        "Closest steady lower bounds:",
        *(
            f"{name}: {min((result['differences'][k][name]['floor'], k) for k in RIVALS)}"
            for name in ("steady", "post_steady")
        ),
    )


def report(folder, as_json=False):
    data = {name: checked(folder, name) for name in ACTORS}
    result = analyze(data)
    if as_json:
        print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))
    else:
        display(result)
