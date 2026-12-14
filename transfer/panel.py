"""Cross-check compact evidence, overlapping paid histories and paired slices.

This checks the reported measurements against the actual open tapes.
Independent generation still requires the source pinned in each receipt.
"""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import fmean

from transfer.study import canonical, estimate


def panel(path):
    report = json.loads((path / "summary.json").read_bytes())
    plan = report["plan"]
    key = sha256((path / "lock.json").read_bytes()).hexdigest()
    if key != report["key"] or plan != json.loads((path / "lock.json").read_bytes())["plan"]:
        raise ValueError(f"{path.name}: wrong lock")
    hashes = []
    cells = {}
    for case in product(*(plan[k] for k in ("areas","calendars","tasks","laws","methods"))):
        raw = gzip.decompress((path / ("-".join(map(str, case)) + ".json.gz")).read_bytes())
        stamp, data = json.loads(raw)
        if stamp != [key, *case] or case in cells:
            raise ValueError(f"Unmatched case {case}")
        cells[case] = data
        hashes.append(sha256(raw).hexdigest())
    if (sha256(canonical(hashes)).hexdigest() != report["evidence"] or len(cells) != report["cells"]
            or sum(row["score"]["turns"] for row in cells.values()) != report["steps"]):
        raise ValueError(f"Evidence drift: {path.name}")
    return plan, cells


def overlap(current, older):
    plan, rows = current
    old, history = older
    if old["namespace"] != plan["namespace"]:
        raise ValueError("Not the same generator")
    common = history.keys() & rows.keys()
    if not common:
        raise ValueError("No matching cases")
    for case in common:
        if any(rows[case][k] != history[case][k] for k in ("tapes","score")):
            raise ValueError(f"Paid history changed {case}")
    return len(common), sum(rows[c]["score"]["turns"] for c in common)


def report(current, field, baseline, tasks):
    plan, rows = current
    plan = {**plan, "tasks":tasks or plan["tasks"]}
    base = baseline or plan["methods"][0]
    for law in plan["laws"]:
        for method in plan["methods"]:
            cells = [(a,i,t) for a,i,t,l,m in rows if l == law and m == method and t in plan["tasks"]]
            values = {k:rows[(*k,law,method)]["score"][field] for k in cells}
            diff = {k:v - rows[(*k,law,base)]["score"][field] for k,v in values.items()}
            print(law, method, round(fmean(values.values()),3), "vs",base,
                  *[round(x,3) for x in estimate(diff,plan)])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path)
    cli.add_argument("--overlap",type=Path,nargs="+")
    cli.add_argument("--field",default="hold")
    cli.add_argument("--base")
    cli.add_argument("--tasks",nargs="+")
    args = cli.parse_args()
    current = panel(args.path)
    for older in args.overlap or []:
        print(older.name, "overlap: cases, paid ticks", *overlap(current, panel(older)))
    report(current,args.field,args.base,args.tasks)
