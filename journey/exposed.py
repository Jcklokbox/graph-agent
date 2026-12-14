"""Descriptive back-check only, not another chance at the locked experiment.

World is the exposed 3/4-action transfer first used before paid-route
development. Import old receipts, pay for every new policy's actions.
"""

import argparse
import gzip
import json
from itertools import product
from pathlib import Path
from statistics import fmean

from journey.rivals import FACTORY
from journey.study import canonical
from revisit.transfer import POPS, SCENES, N, World


def recover(folder):
    old = json.loads((folder / "boundary.json").read_bytes())["receipts"]
    rows = {}
    for k, i in product(POPS, range(N)):
        rivals = {
            rival: json.loads((folder / "transfer" / f"{rival}-{k}-{i:02}.json").read_bytes())["pairs"]
            for rival in ("views", "excess")
        }
        for s in SCENES:
            key = f"{k}/{i}/{s}"
            rows[key] = {
                "parent": old[key]["graded"],
                **{rule: records[s] for rule, records in rivals.items()},
            }
    return rows


def audit(ledger, historical=None, repeat=False):
    make = historical is not None
    if make and ledger.exists():
        raise FileExistsError(ledger)
    data = recover(historical) if make else json.loads(gzip.decompress(ledger.read_bytes()))
    result = {}
    for k, i, s in product(POPS, range(N), SCENES):
        game = World(k, i, s)
        records = data[f"{k}/{i}/{s}"]
        for policy in ("route", "last"):
            if make:
                records[policy] = game.pair(build=FACTORY[policy])[0]
            elif repeat and records[policy] != game.pair(build=FACTORY[policy])[0]:
                raise ValueError("Old comparison: policy did not reproduce")
        if set(records) != {"route", "parent", "views", "excess", "last"}:
            raise ValueError("Old comparison: incomplete opponents")
        result[k, i, s] = {a: game.pair(saved=t)[1]["earned"] for a, t in records.items()}
    if len(result) != len(data):
        raise ValueError("Unexpected records")
    if make:
        ledger.write_bytes(gzip.compress(canonical(data), compresslevel=5, mtime=0))
    return {
        s: {
            a: fmean(row[a] for (_, _, name), row in result.items() if s is None or name == s)
            for a in next(iter(result.values()))
        }
        for s in (*SCENES, None)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tape", type=Path)
    parser.add_argument("--from-evidence", type=Path)
    parser.add_argument("--repeat", action="store_true")
    opts = parser.parse_args()
    rows = audit(opts.tape, opts.from_evidence, opts.repeat)
    names = sorted(rows[None])
    print("Exposed transfer, reward/100:", *names)
    for scene, records in rows.items():
        print(scene or "ALL", *[f"{records[name]:.3f}" for name in names])
