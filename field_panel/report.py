"""Audit one complete cohort without retraining. Can also seal a new run."""

import argparse
import ast
import csv
import gzip
import io
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

from field_panel.metrics import interval, summary
from field_panel.run import ACTORS, FROZEN, PANEL, ROOT, SIMPLE, guard_counts, old_hash
from field_panel.worlds import BUNDLES, HORIZON, TASKS, Tape, play

FIRST = PANEL / "data" / "first"
FREEZE = ROOT.parent / "frozen-v60" / "development"


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def files_for(key, header, freeze):
    if not header:
        raise ValueError("Missing source inventory")
    if key == "v60":
        if old_hash(freeze) != FROZEN:
            raise ValueError("Need the exact historic development export for source verification")
        root = freeze
    elif key in SIMPLE:
        root = ROOT
    else:
        root = ROOT / "development"
    if key == "v60" and "agents/v60.py" not in header:
        raise ValueError("Aliased controller")
    for f, known in header.items():
        path = (root / f).resolve()
        if path.suffix != ".py" or not path.is_relative_to(root):
            raise ValueError("Unexpected module path")
        data = path.read_bytes()
        block = ast.parse(data)
        if key in SIMPLE:
            block.body = [
                n for n in block.body if isinstance(n, ast.ClassDef) and n.name in {"Coin", ACTORS[key][1]}
            ]
        if [sha256(data).hexdigest(), *guard_counts(block)] != known:
            raise ValueError(f"Source mismatch: {f}")


class Trace:
    def __init__(self, row):
        text = row["actions"]
        if len(text) != HORIZON or set(text) - set("01"):
            raise ValueError("Invalid actions")
        self.actions = iter(map(int, text))

    def step(self, x):
        return next(self.actions)

    def learn(self, y):
        pass


def inspect(group, cohort, n, key):
    by = {(r["task"], r["branch"]): r for r in group}
    if len(group) != 15 or len(by) != 15:
        raise ValueError("Missing or repeated life")
    for task in TASKS:
        tape = Tape(cohort, n, task)
        for k in tape.branches:
            row = by[task, k]
            replay = play(tape, k, Trace(row), "replay")
            for f in ("actions", "rewards"):
                if row[f][: tape.cut] != by[task, "live"][f][: tape.cut]:
                    raise ValueError("Wrong matched prefix")
            if not 0 <= row["split"] <= row["compared"] <= HORIZON or key != "main" and row["compared"]:
                raise ValueError("Invalid branch counts")
            # These two counters are internal observations, not inferable from a trace.
            replay.update(split=row["split"], compared=row["compared"])
            if replay != row:
                raise ValueError(f"Invalid record for {key}/{n}/{task}/{k}")
    return by


def collect(folder):
    result = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_bytes())
        key = data["identity"]["actor"]
        n = data["bundle"]
        if path.name != f"{key}-{n:02}.json" or key not in ACTORS or n not in range(BUNDLES):
            raise ValueError("Unexpected input record")
        item = result.setdefault(key, {"id": data["identity"], "blocks": {}})
        if item["id"] != data["identity"] or str(n) in item["blocks"]:
            raise ValueError("Source drift or duplicate bundle")
        item["blocks"][str(n)] = data["rows"]
    return result


def check_lock():
    """Catch accidental changes to the common benchmark across releases."""
    hashes = json.loads((PANEL / "lock.json").read_bytes())["engine_sha256"]
    if set(hashes) != {"PROTOCOL.md", "controls.py", "worlds.py", "run.py", "metrics.py"}:
        raise ValueError("Unexpected engine inventory")
    for f, h in hashes.items():
        if sha256((PANEL / f).read_bytes()).hexdigest() != h:
            raise ValueError(f"{f} differs from the 1.0 freeze. Start a new series.")


def audit(result, freeze=None):
    check_lock()
    if set(result) != set(ACTORS):
        raise ValueError("A published panel requires all controllers")
    scores = {}
    groups = {}
    cohort = result["main"]["id"]["cohort"]
    for key in ACTORS:
        data = result[key]
        identity = data["id"]
        if identity["actor"] != key or identity["cohort"] != cohort or identity["panel"] != "field-1.0":
            raise ValueError("Wrong panel or cohort")
        for f, field in (("PROTOCOL.md", "protocol"), ("worlds.py", "worlds")):
            if identity[field] != sha256((PANEL / f).read_bytes()).hexdigest():
                raise ValueError(f"Panel drift: {f}")
        inv = identity["sources"]
        if freeze is not None:
            files_for(key, inv, freeze.resolve())
        if set(data["blocks"]) != {str(i) for i in range(BUNDLES)}:
            raise ValueError("Missing or duplicated bundle")
        blocks = groups[key] = [inspect(data["blocks"][str(i)], cohort, i, key) for i in range(BUNDLES)]
        item = scores[key] = summary(blocks)
        item["guards"] = sum(v[1] for v in inv.values())
        item["numeric_guards"] = sum(v[2] for v in inv.values())
        item["modules"] = len(inv)
        item["static"] = mean(z["noise", "static"]["hit"] / 64 for z in blocks)
        item["by_task"] = {}
        for pair in blocks[0]:
            rows = [z[pair] for z in blocks]
            item["by_task"]["/".join(pair)] = {
                "reward": mean(r["rewards"].count("1") / HORIZON for r in rows),
                "split": sum(r["split"] for r in rows),
                "compared": sum(r["compared"] for r in rows),
                "trials": sum(r["total"] for r in rows),
            }
    for k, item in scores.items():
        item["deltas"] = {}
        for other, control in scores.items():
            ds = [a - b for a, b in zip(item["observations"], control["observations"])]
            identical = sum(
                x[tag]["actions"] == y[tag]["actions"] for x, y in zip(groups[k], groups[other]) for tag in x
            )
            item["deltas"][other] = {
                "interval": interval(ds),
                "wins": sum(v > 0 for v in ds),
                "ties": ds.count(0),
                "same": identical,
            }
    return {"panel": "field-1.0", "cohort": cohort, "actors": scores}


def csv_table(report):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "actor",
            "task",
            "A",
            "B",
            "B_95low",
            "B_95high",
            "first",
            "null",
            "difference",
            "positive_pairs",
            "ties",
            "p_sign",
            "p_holm",
            "pass",
            "failed_checks",
        ]
    )
    for key in ACTORS:
        for t in TASKS:
            r = report["actors"][key]["scores"][t]
            writer.writerow(
                [
                    key,
                    t,
                    r["a"],
                    *r["b95"],
                    r["first"],
                    r["n"],
                    r["contrast"],
                    r["wins"],
                    r["ties"],
                    r["p"],
                    r["adjusted"],
                    int(r["passed"]),
                    "".join(r["failed"]),
                ]
            )
    return output.getvalue().encode()


def show(report):
    print(report["panel"], report["cohort"])
    print("Agent      Reward/100 95% interval     pass   guards numeric   static - flicker (pp)")
    for k in ACTORS:
        r = report["actors"][k]
        x, l, h = r["rewards"]
        print(
            f"{k:10} {x:5.2f} [{l:5.2f}, {h:5.2f}]     {r['coverage']}/7  {r['guards']:6}   {r['numeric_guards']:4}   {100 * r['distractor'][0]:+.1f}"
        )
    print("B: preferred choices (%), + confirms the full A/B/null/contrast/sign check.")
    print(" " * 11, *[f"{t:>9}" for t in TASKS])
    for k in ACTORS:
        scores = report["actors"][k]["scores"]
        print(
            f"{k:10} ", *[f"{100 * scores[t]['b']:8.1f}{'+' if scores[t]['passed'] else ' '}" for t in TASKS]
        )


def read(base, freeze=None):
    records = json.loads(gzip.decompress((base / "records.json.gz").read_bytes()))
    output = audit(records, freeze)
    if (base / "summary.json").read_bytes() != canonical(output) or (
        base / "skills.csv"
    ).read_bytes() != csv_table(output):
        raise ValueError("Saved scores differ from recalculation")
    return records, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=FIRST, help="Directory with sealed records")
    parser.add_argument("--seal", type=Path, help="Raw run to check and seal to a NEW --data directory")
    parser.add_argument("--sources", action="store_true", help="Verify all controller sources as well")
    parser.add_argument("--freeze", type=Path, default=FREEZE)
    args = parser.parse_args()
    base = args.data
    if args.seal:
        records = collect(args.seal)
        output = audit(records, args.freeze)
        # Never overwrite released evidence. Write only after validation.
        base.mkdir(parents=True, exist_ok=False)
        (base / "records.json.gz").write_bytes(gzip.compress(canonical(records), mtime=0))
        (base / "summary.json").write_bytes(canonical(output))
        (base / "skills.csv").write_bytes(csv_table(output))
    else:
        _, output = read(base, args.freeze if args.sources else None)
    show(output)


if __name__ == "__main__":
    main()
