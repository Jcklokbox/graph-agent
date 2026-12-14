"""Is the optional graded meter safe on the old multi-action transfer?

Descriptive, *not* independent of the exposed package transfer.
Recover earlier policies' payments by replay, never by assuming that
one policy would have seen another policy's history. Recompute new ones.
"""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import fmean

from field_panel.run import guard_counts
from revisit.report import estimate
from revisit.resolution import GRADED, PRODUCT, graded, previous
from revisit.retention import Book, replay
from revisit.track import canonical
from revisit.transfer import POPS, SCENES, H, N, World


def cells(job):
    folder, prior, k, i = job
    policies = {"graded": graded().func, "previous": previous(prior).func, "table": Book}
    saved = {key: replay(folder, k, i, key) for key in ("revisit", "installed", "views", "excess", "local")}
    out = {}
    for task in SCENES:
        game = World(k, i, task)
        rows = {key: game.pair(saved=records[task])[1] for key, records in saved.items()}
        packed = {}
        for key, policy in policies.items():
            receipt, rows[key] = game.pair(build=policy)
            if game.pair(saved=receipt)[1] != rows[key]:
                raise ArithmeticError("Inconsistent transfer payment")
            packed[key] = receipt
        if game.n == 1 and packed["previous"] != packed["graded"]:
            raise ArithmeticError("Binary transfer changed")
        out[k, i, task] = rows, packed
    return out


def compare(table, key, metric, relative=False, scenes=SCENES):
    def value(k, i, task):
        row = table[k, i, task][0]
        return row["graded"][metric] - row[key][metric] if relative else row[key][metric]

    v = estimate({str(k): [fmean(value(k, i, task) for task in scenes) for i in range(N)] for k in POPS})
    del v["floor"]
    return v


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("prior", type=Path)
    cli.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    args = cli.parse_args()
    graded()
    previous(args.prior)
    import graph_agent.revisit as controller

    todo = product((args.folder,), (args.prior,), POPS, range(N))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        table = {at: r for item in pool.map(cells, todo) for at, r in item.items()}
    one = next(iter(table.values()))[0]
    scores = {k: {m: compare(table, k, m) for m in v} for k, v in one.items()}
    deltas = {k: {m: compare(table, k, m, True) for m in v} for k, v in one.items() if k != "graded"}
    code = Path(controller.__file__).read_text()
    results = {
        "prior": PRODUCT,
        "product": GRADED,
        "matched_binary": len(POPS) * N * len(SCENES) * H,
        "scores": scores,
        "differences": deltas,
        "guards": guard_counts(ast.parse(code)),
        "lines": len(code.splitlines()),
        "families": {f: {k: compare(table, k, "earned", scenes=(f,))["mean"] for k in one} for f in SCENES},
        "receipts": {f"{k}/{i}/{f}": r[1] for (k, i, f), r in table.items()},
    }
    print(canonical(results).decode())


if __name__ == "__main__":
    main()
