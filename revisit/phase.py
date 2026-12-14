"""Read a verified second-contest summary; decompose lifetime *receipts*.

Not a replacement decision rule. The two worlds share a common prefix.
For a rival d_pre + .5*(d_steady - d_pre) + .5*(d_changed - d_pre)
is the lifetime difference. d_post reported by the primary analysis is
separately normalized by the post-cut duration. The denominators matter.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from revisit.bottleneck import average, choices, ledger
from revisit.contest import COHORTS, PART, check, games, signature
from revisit.lives import N
from revisit.scoring import score
from revisit.track import canonical


def phase(d):
    means = {
        k: d[k]["mean"]
        for k in (
            "earned",
            "setup",
            "steady",
            "changed",
            "post_steady",
            "post_changed",
            "current_only",
            "current_post",
            "expected",
        )
    }
    init = means["setup"]
    stable, changed = means["steady"] - init, means["changed"] - init
    net = init + 0.5 * (stable + changed)
    if not math.isclose(net, means["earned"], abs_tol=1e-8):
        raise ValueError("No common prefix decomposition")
    fam = sorted((v["mean"], k) for k, v in d["families"].items())
    before = sum(m for m, k in fam[:-1]) / 8
    before2 = sum(m for m, k in fam[:-2]) / 7
    odds = (
        means["steady"] / (means["steady"] - means["changed"])
        if means["steady"] != means["changed"]
        else None
    )
    return {
        "full": means["earned"],
        "reward_rate": means["expected"],
        "pre": init,
        "post_unchanged": stable / 2,
        "post_improved": changed / 2,
        "mix_0": means["steady"],
        "mix_10": means["steady"] * 0.9 + means["changed"] * 0.1,
        "mix_100": means["changed"],
        "pivot": odds if odds is not None and 0 <= odds <= 1 else None,
        "after": means["post_changed"],
        "stable_after": means["post_steady"],
        "top_task": fam[-1][1],
        "other8": before,
        "second": fam[-2][1],
        "other7": before2,
        "wins": sum(x > 0 for x, y in fam),
        "direct": means["current_only"],
        "direct_after": means["current_post"],
        "families": {k: v for v, k in fam},
    }


def related(folder):
    keys = ("candidate", "revisit", "views", "linked", "no-loop", "no-carry", "no-clock")
    ledger_rows = {k: [] for k in keys}
    for s in COHORTS:
        for i in range(0, N, PART):
            cases = games(s, i)
            rows = {
                k: check(
                    json.loads((folder / f"{k}-{s}-{i:02d}.json").read_bytes()),
                    {"participant": k, "cohort": s, "start": i, "source": signature()},
                )
                for k in keys
            }
            for j, ((_, _, f), game) in enumerate(cases.items()):
                if f != "return":
                    continue
                oracle = choices(game, True)
                for k, group in rows.items():
                    score(game, group[j])
                    ledger_rows[k].append(ledger(game, group[j], True, oracle))
    return {k: average(v) for k, v in ledger_rows.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("verified", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    results = json.loads(args.verified.read_bytes())
    if results["source"] != signature():
        raise ValueError("Another study")
    table = {k: phase(d) for k, d in results["differences"].items()}
    for k, record in table.items():
        if not math.isclose(fmean(record["families"].values()), record["full"], abs_tol=1e-8):
            raise ValueError(f"Invalid family weights: {k}")
    print(
        canonical(
            {"source": signature(), "differences": table, "after_release": related(args.folder)}
        ).decode()
    )


if __name__ == "__main__":
    main()
