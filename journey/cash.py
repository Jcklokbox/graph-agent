"""Supplementary accounting. No choices, no weights, no new qualification rule.

Rebuild the six excursion totals by grouping physical ticks into complete
or truncated *trips*. Do not call the scorer's life(), pair() or metric().
Only use fixed boards, potential coins and the actions actually paid for.
"""

import argparse
import gzip
import json
from pathlib import Path
from statistics import fmean

from journey.rivals import FACTORY, PRIMARY
from journey.roads import EXCURSIONS
from journey.study import CELLS, COUNT, GROUP, PLACES, case, key


def appointments(game):
    stops = game.places[: game.spec.horizon]
    starts = [t for t, leg in enumerate(stops) if leg.start]
    assert starts[0] == 0
    for i, t in enumerate(starts):
        next_t = starts[i + 1] if i + 1 < len(starts) else len(stops)
        due = [j for j in range(t, next_t) if stops[j].settle]
        if len(due) != 1 and (len(due) or next_t != len(stops)):
            raise ValueError("Missing or repeated settlement")
        f = stops[t].label
        fee = game.charge if game.scene == "toll" and f == 5 else 0.0
        yield t, (due[0] if due else None), game.routing[f], fee


def check(game, schedule, trace):
    h = game.spec.horizon
    split = game.cut
    result = {"paid": 0.0, "old": 0.0, "same": 0.0, "new": 0.0, "knowing": 0.0}
    for side in (0, 1):
        start = side * 2 * h
        actions = trace[start : start + h]
        payments = trace[start + h : start + 2 * h]
        expected = [0.5] * h
        optimum = 0.0
        for t, j, route, fee in schedule:
            d = route[actions[t]]
            after = side == 1 and t >= split
            expected[t] += fee if d == 0 else 0.0
            if j is None:
                # Even a truncated trip may collect the immediate premium.
                optimum += fee
                continue
            expected[j] = game.high if after and d == 1 else game.rates[d]
            best = max(
                p + (fee if k == 0 else 0.0) if not (after and k == 1) else game.high
                for k, p in enumerate(game.rates)
            )
            optimum += best - 0.5
        for t, cmd in enumerate(actions):
            uniforms = game.draws[t][0 if game.spec.common else cmd]
            if payments[t] != sum(u < expected[t] for u in uniforms):
                raise ValueError("Ledger does not match its paid lotteries")
        factor = 50.0 / h
        result["paid"] += factor * sum(payments) / game.spec.units
        result["knowing"] += factor * (0.5 * h + optimum)
        result["old"] += factor * sum(expected[:split])
        result["new" if side else "same"] += factor * sum(expected[split:])
    result["expected"] = result["old"] + result["same"] + result["new"]
    if result["expected"] > result["knowing"] + 1e-9:
        raise ValueError("Impossible expected return above the schedule-aware ceiling")
    return result


def analyze(path):
    summary = json.loads((path / "summary.json").read_bytes())
    by = {k: [] for k in FACTORY}
    for p in PLACES:
        for start in range(0, COUNT, GROUP):
            tapes = {
                k: json.loads(gzip.decompress((path / key(k, p, start)).read_bytes()))["traces"]
                for k in FACTORY
            }
            for i in range(start, start + GROUP):
                for label in EXCURSIONS:
                    game = case(p, i, label)
                    schedule = list(appointments(game))
                    pos = (i - start) * len(CELLS) + CELLS.index(label)
                    for k in FACTORY:
                        bits = bytes(map(int, tapes[k][pos]))
                        by[k].append(check(game, schedule, bits))

    totals = {k: {col: fmean(r[col] for r in rows) for col in rows[0]} for k, rows in by.items()}
    for k, row in totals.items():
        for a, b in (("paid", "earned"), ("expected", "expected")):
            if abs(row[a] - summary["main"][k][b]["mean"]) > 1e-8:
                raise ValueError("Independent accounting disagrees with paired study")
    candidate = totals[PRIMARY]
    out = {}
    for k, row in totals.items():
        if k == PRIMARY:
            continue
        gap = {m: candidate[m] - row[m] for m in ("paid", "expected", "old", "same", "new")}
        headroom = row["knowing"] - row["expected"]
        gap["headroom_closed_pct"] = 100 * gap["expected"] / headroom
        gap["paid_residual"] = gap["paid"] - gap["expected"]
        out[k] = gap
    return {"accounting": totals, "gap": out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    print(json.dumps(analyze(parser.parse_args().receipts), sort_keys=True, indent=2))
