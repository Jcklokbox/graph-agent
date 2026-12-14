"""Can an age premium actually change a paid decision?

Post-registration diagnostics only. Reproduce actions and rewards on the
second contest's fixed-payout and varying-cost episodes, tracing BEFORE
feedback. Restrict causal language to *this comparison* in *this state*:
the rest of the controller still knows about the history. Removing time
for a whole life is a different (pre-registered no-clock) intervention.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from revisit.contest import COHORTS, PART, check, games, signature
from revisit.contest_actors import build
from revisit.lives import N, play
from revisit.report import estimate
from revisit.scoring import pack, score
from revisit.track import canonical


def inspect(game, receipt, create):
    """Trace the original improved world only, not an imagined next action."""
    score(game, receipt)
    decisions = []

    def log(t, actor, action):
        snap = actor.last_decision
        if len(decisions) != t or snap.action != action:
            raise ValueError("Trace out of order")
        decisions.append(snap)

    a, y = play(game, create, True, observe=log)
    if pack((a, y)) != receipt[len(receipt) // 2 :]:
        raise ValueError("Not the recorded trajectory")
    return decisions, a, y


def tariff(game, trace):
    """Differences over actual available opportunities, not just favorable probes."""
    decisions, actions, _ = trace
    table = {}
    for price, cheap in (("cheap", True), ("dear", False)):
        slots = [t for t, o in enumerate(game.offers[: game.cut]) if o.cheap is cheap]
        probes = [t for t in slots if int(actions[t]) != game.offers[t].main]
        avoided = [t for t in slots if int(actions[t]) == game.offers[t].main and decisions[t].recheck]
        n = len(slots)
        table[price] = 100 * len(probes) / n
        table[price + "_induced"] = 100 * sum(decisions[t].recheck for t in probes) / n
        table[price + "_prevented"] = 100 * len(avoided) / n
        table[price + "_net"] = table[price + "_induced"] - table[price + "_prevented"]
    return table


def first(game, trace):
    """Count *all* lives, then describe the first real paid attempt, including misses."""
    decisions, actions, rewards = trace
    old = game.offers[0].main
    t = actions.find(str(1 - old), game.cut)
    if t < 0:
        return {"tested": False, "clock": False, "known": False, "strict": False}, None
    d = decisions[t]
    won = [sum(int(r) for a, r in zip(actions[:t], rewards[:t], strict=True) if int(a) == j) for j in (0, 1)]
    tried = [actions[:t].count(str(j)) for j in (0, 1)]
    known = min(tried) >= 2 and won[old] * tried[1 - old] > won[1 - old] * tried[old]
    strict = d.recheck and known and int(actions[t - 1]) == old and rewards[t - 1] == "1"
    event = {"tested": True, "clock": d.recheck, "known": known, "strict": strict}
    if not strict:
        return event, None
    return event, {
        "old": old,
        "cut": game.cut,
        "turn": t,
        "won": won,
        "tried": tried,
        "before_age": d.before_clock,
        "scores": d.scores,
        "selected": d.action,
        "text": d.explain(),
        "paid": int(rewards[t]),
        "actions_since": actions[t : t + 16],
        "feedback_since": rewards[t : t + 16],
    }


def part(job):
    folder, cohort, start = job
    records = json.loads((folder / f"candidate-{cohort}-{start:02d}.json").read_bytes())
    rows = check(
        records, {"participant": "candidate", "cohort": cohort, "start": start, "source": signature()}
    )
    create = build("candidate")
    for_check = games(cohort, start)
    probes, tolls, examples = [], [], []
    for ((s, i, f), g), data in zip(for_check.items(), rows, strict=True):
        if f == "tariff":
            tolls.append(tariff(g, inspect(g, data, create)))
        if f == "plain":
            event, sample = first(g, inspect(g, data, create))
            probes.append(event)
            if sample:
                examples.append(dict(cohort=s, bundle=i, **sample))
    return cohort, probes, tolls, examples


def explain(folder, jobs):
    todo = [(folder, s, i) for s in COHORTS for i in range(0, N, PART)]
    probes, examples = [], []
    tolls = {s: [] for s in COHORTS}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for s, p, rows, found in pool.map(part, todo):
            probes.extend(p)
            examples.extend(found)
            tolls[s].extend(rows)
    if len(probes) != len(COHORTS) * N or any(len(t) != N for t in tolls.values()):
        raise ValueError("Missing lives")
    counts = {k: sum(r[k] for r in probes) for k in probes[0]}
    by_price = {
        k: fmean(r[k] for rows in tolls.values() for r in rows) for k in next(iter(tolls.values()))[0]
    }
    premium = estimate({s: [r["cheap_net"] - r["dear_net"] for r in groups] for s, groups in tolls.items()})
    del premium["floor"]
    return {
        "source": signature(),
        "denominator": len(probes),
        "first": counts,
        "first_strict": next(iter(examples), None),
        "tariff": by_price,
        "net_gap": premium,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 9))
    args = parser.parse_args()
    print(canonical(explain(args.folder, args.jobs)).decode())


if __name__ == "__main__":
    main()
