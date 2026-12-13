"""Print checked summaries of saved discovery records, without running a learner.

From development/: python -m eval.scripts.read_discovery look inquiry
"""

import argparse
import csv
from dataclasses import fields
from functools import partial
from pathlib import Path

from eval.scripts import budget_probe as budget
from eval.scripts import collection_probe as collection
from eval.scripts import continue_probe as continuing
from eval.scripts import contrast_probe as contrast
from eval.scripts import crossed_probe as crossed
from eval.scripts import distinction_probe as direct
from eval.scripts import inquiry_probe as inquiry
from eval.scripts import look_probe as look
from eval.scripts import recall_probe as recall
from eval.scripts import relay_probe as relay
from eval.scripts import route_probe as route

ROOT = Path(__file__).resolve().parents[2] / "results" / "discovery"
REPORTS = {
    "direct": (direct.Episode, direct.display),
    "routes": (route.Record, route.display),
    "matched": (route.Record, partial(route.display, policies=("current", "routes"))),
    "relay": (relay.Record, relay.display),
    "crossed": (crossed.Record, crossed.display),
    "look": (look.Record, look.display),
    "look_free": (look.Record, look.display),
    "exposure": (collection.Result, collection.display),
    "greedy": (collection.Live, partial(collection.display, live="greedy")),
    "grouped": (collection.Live, partial(collection.display, live="grouped")),
    "exact": (collection.Live, partial(collection.display, live="exact")),
    "continued": (continuing.Record, continuing.display),
    "inquiry": (inquiry.Record, inquiry.display),
    "conflicts": (inquiry.Conflict, inquiry.report_conflicts),
    "recall": (recall.Record, recall.display),
    "prefix": (recall.Prefix, recall.prefix_display),
    "contrast": (contrast.Record, partial(contrast.display, relevance=True)),
    "fresh": (contrast.Record, partial(contrast.display, fresh=True)),
    "budget": (budget.Record, budget.display),
}


def decode(kind, value):
    if kind == (int | None):
        return int(value) if value else None
    if kind == (float | None):
        return float(value) if value else None
    return kind(value)


def read(source, record):
    reader = csv.reader(source, strict=True)
    columns = fields(record)
    if next(reader, None) != [field.name for field in columns]:
        raise ValueError(f"Unexpected columns for {record.__module__}")
    return [
        record(*(decode(field.type, value) for field, value in zip(columns, row, strict=True)))
        for row in reader
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="*", help=", ".join(REPORTS))
    jobs = parser.parse_args().reports or list(REPORTS)
    if not set(jobs) <= REPORTS.keys():
        parser.error("Choose reports from: " + ", ".join(REPORTS))
    print("Saved records only. Summaries check coverage, not current learner behavior.")
    for name in jobs:
        record, display = REPORTS[name]
        path = ROOT / f"{name}.csv"
        with path.open(newline="") as src:
            rows = read(src, record)
        print(f"\n{path.name} ({len(rows)} rows)")
        display(rows)


if __name__ == "__main__":
    main()
