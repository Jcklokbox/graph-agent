"""Second, separate registered comparison. Never rescore the initial study."""

from statistics import fmean

from revisit.contest_actors import FAST, FULL, NOTEBOOKS
from revisit.lives import TASKS, N
from revisit.report import estimate
from revisit.track import OLD


def compare(tables, cohorts):
    if set(tables) not in (set(FAST), set(FULL)):
        raise ValueError("Missing policies")

    def measure(name, what, against=None, scenes=TASKS):
        def delta(s, i, f):
            here = (s, i, f)
            value = tables[name][here][what]
            return value if against is None else value - tables[against][here][what]

        data = {s: [fmean(delta(s, i, f) for f in scenes) for i in range(N)] for s in cohorts}
        stats = estimate(data)
        stats["floor"] = stats["mean"] - 3.75 * stats["se"]
        return stats

    metrics = (
        "earned",
        "steady",
        "changed",
        "setup",
        "post_steady",
        "post_changed",
        "dividend",
        "contrast",
        "expected",
        "timely",
    )
    scores = {}
    families = {f: {} for f in TASKS}
    differences = {}
    for name, rows in tables.items():
        scores[name] = {m: measure(name, m) for m in metrics}
        scores[name]["pooled"] = sum(
            v.length * scores[name]["earned"]["cohorts"][s] for s, v in cohorts.items()
        ) / sum(v.length for v in cohorts.values())
        for scene in TASKS:
            cases = [r for (_, _, f), r in rows.items() if f == scene]
            families[scene][name] = {k: fmean(row[k] for row in cases) for k in cases[0]}
        if name == "candidate":
            continue
        d = {m: measure("candidate", m, name) for m in metrics}
        d["current_only"] = measure("candidate", "earned", name, TASKS[:6])
        d["current_post"] = measure("candidate", "post_changed", name, TASKS[:6])
        d["families"] = {f: measure("candidate", "earned", name, (f,)) for f in TASKS}
        differences[name] = d

    def tests(key):
        d = differences[key]
        return {
            "margin": (d["earned"]["mean"] >= 0.5 if key != "revisit" else d["earned"]["mean"] > 0),
            "positive_bound": d["earned"]["floor"] > 0,
            "replication": min(d["earned"]["cohorts"].values()) > 0,
            "after_improvement": d["post_changed"]["mean"] > 0,
            "steady": d["steady"]["floor"] > -1,
            "after_steady": d["post_steady"]["floor"] > -1,
        }

    rivals = (*NOTEBOOKS, "revisit")
    complete = set(tables) == set(FULL)
    if complete:
        rivals += OLD
    gates = {name: tests(name) for name in rivals}
    plain, release = (families[f]["candidate"] for f in ("plain", "return"))
    select = measure("candidate", "selection", scenes=("tariff",))
    behavior = {
        "acquire": plain["acquisition"] >= 70 and plain["hold"] >= 75,
        "use": plain["use"] >= 60 and plain["contrast"] >= 40,
        "prompt": plain["on_time"] >= 60,
        "selective": select["mean"] >= 5 and select["ci95"][0] > 0,
        "sequence": min(release[k] for k in ("acquisition", "hold", "use")) >= 70,
        "clock": min(differences["no-clock"][k]["mean"] for k in ("post_changed", "contrast")) > 0,
    }
    good = all(all(v.values()) for v in gates.values()) and all(behavior.values())
    return {
        "complete": complete,
        "clear_so_far": good,
        "passed": good and complete,
        "pairs_per_actor": N * len(TASKS) * len(cohorts),
        "decisions_per_actor": 2 * N * len(TASKS) * sum(s.length for s in cohorts.values()),
        "rivals": gates,
        "behavior": behavior,
        "price": select,
        "scores": scores,
        "differences": differences,
        "families": families,
    }


def display(summary):
    print(
        "Paid rechecks:", ("PASS" if summary["passed"] else "FAIL") if summary["complete"] else "partial only"
    )
    print(
        "Challenger      reward/100    difference   95% interval     post changed     steady    post steady"
    )
    print("candidate     ", f"{summary['scores']['candidate']['earned']['mean']:8.3f}")
    for k, d in summary["differences"].items():
        value = summary["scores"][k]["earned"]["mean"]
        a, b = d["earned"]["ci95"]
        print(
            f"{k:<15}{value:8.3f} {d['earned']['mean']:+12.3f}  [{a:+6.3f},{b:+6.3f}]",
            *(f"{d[m]['mean']:+12.3f}" for m in ("post_changed", "steady", "post_steady")),
        )
    for name, gates in {**summary["rivals"], "behavior": summary["behavior"]}.items():
        if not all(gates.values()):
            print("STOP:", name, *[k for k, v in gates.items() if not v])
    for name in ("views", "linked"):
        print("Current frames vs", name, summary["differences"][name]["current_only"])
    print("Source:", summary["source"])
