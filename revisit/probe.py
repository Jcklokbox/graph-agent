"""Additional challenge and decision audit. Never changes the registered verdict."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from revisit.lives import SETS, TASKS, N, play, tape
from revisit.report import measure
from revisit.scoring import pack, score
from revisit.stack import Stack
from revisit.track import PART, canonical, checked, factory, lock


def records(folder, name):
    # First validate the registered identity, checksums and paired feedback.
    checked(folder, name)
    for cohort in SETS:
        for start in range(0, N, PART):
            file = folder / f"{name}-{cohort}-{start:02}.json"
            pairs = json.loads(file.read_bytes())["pairs"]
            for i in range(PART):
                for j, f in enumerate(TASKS):
                    yield (cohort, start + i, f), pairs[i * len(TASKS) + j]


def trace(game, build):
    # The observer reads the decision after step() and before the outcome, never feeding it back.
    decisions = []
    hold = play(game, build, False, observe=lambda t, who, a: decisions.append(who.last_decision))
    live = play(game, build, True)
    result = pack(hold + live)
    rows = []
    for t, (offer, d) in enumerate(zip(game.offers, decisions, strict=True)):
        if t >= game.cut or offer.cheap is None:
            continue
        proposed = d.action != offer.main
        rows.append((offer.cheap, proposed, d.recheck and proposed, d.recheck and not proposed))

    def diff(j):
        return 100 * (fmean(r[j] for r in rows if r[0]) - fmean(r[j] for r in rows if not r[0]))

    metrics = {"reversed": 100 * fmean(d.recheck for d in decisions)}
    if rows:
        metrics.update(attempt=diff(1), induced=diff(2), suppressed=diff(3))
    return result, metrics


def identity():
    here = Path(__file__)
    return sha256(lock().encode() + here.read_bytes() + here.with_name("stack.py").read_bytes()).hexdigest()


def generate(folder):
    pairs = {}
    for (cohort, i, f), registered in records(folder, "revisit"):
        game = tape(cohort, i, f)
        reproduced, observed = trace(game, factory("revisit"))
        if reproduced != registered:
            raise ValueError("Binary candidate did not reproduce its decisions")
        other = pack(play(game, Stack, False) + play(game, Stack, True))
        score(game, other)
        pairs[f"{cohort}.{i}.{f}"] = [registered, observed, other]
    return {"source": identity(), "pairs": pairs}


def report(folder, record):
    if record["source"] != identity():
        raise ValueError("Different audit source")
    other = {}
    agent = {}
    counters = {}
    for key, raw in records(folder, "revisit"):
        cohort, i, f = key
        recorded, metrics, book = record["pairs"][f"{cohort}.{i}.{f}"]
        if recorded != raw:
            raise ValueError("Different candidate choices")
        game = tape(*key)
        agent[key] = score(game, raw)
        other[key] = score(game, book)
        counters[key] = metrics
        if f in ("tariff", "local") and abs(agent[key]["selection"] - metrics["attempt"]) > 1.0e-9:
            raise ValueError("Cost diagnostic disagrees with ledger")
    if len(record["pairs"]) != len(agent):
        raise ValueError("Unexpected extra pairs")
    return {
        "source": record["source"],
        "stack": measure(other, "earned"),
        "difference": {
            c: measure(agent, c, other)
            for c in ("earned", "changed", "steady", "post_changed", "post_steady", "contrast")
        },
        "current_only": measure(agent, "earned", other, TASKS[:6]),
        "unchanged_reversals": {f: measure(counters, "reversed", families=(f,)) for f in TASKS},
        "tariff": {
            c: measure(counters, c, families=("tariff",)) for c in ("attempt", "induced", "suppressed")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("record", type=Path)
    parser.add_argument("--run", action="store_true", help="Re-simulate candidate and supplemental notebook")
    args = parser.parse_args()
    if args.run:
        record = generate(args.folder)
        packed = canonical(record)
        with args.record.open("xb") as target:
            target.write(gzip.compress(sha256(packed).digest() + packed, mtime=0))
    data = gzip.decompress(args.record.read_bytes())
    if data[:32] != sha256(data[32:]).digest():
        raise ValueError("Corrupt audit")
    print(json.dumps(report(args.folder, json.loads(data[32:])), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
