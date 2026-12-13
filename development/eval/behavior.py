"""Shared interface of the small, exposed behavioral probes."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple, fields
from multiprocessing import get_context
from pathlib import Path

from research.distinctions import Question


def vote(values):
    """Report a preference, not the result of a tie-breaking draw."""
    a, b = values
    return "." if abs(a - b) <= 1e-10 else str(int(b > a))


def show(tree, indent=""):
    if isinstance(tree, Question):
        saving = "" if tree.unsplit_bits is None else f" (saves {tree.unsplit_bits - tree.bits:.2f} bits)"
        print(f"{indent}ask sensor {tree.sensor}{saving}")
        for bit, child in enumerate(tree.children):
            show(child, f"{indent}  {bit}: ")
        return
    table = tree.current
    date = "all" if tree.since is None else f"since t={tree.since}"
    mode = "separate" if table.separate else "shared"
    p = tuple(round(table.probabilities(a)[1], 3) for a in (0, 1))
    print(f"{indent}{date}, {mode}: {table.counts} -> p={p}")


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--example", type=int)
    parser.add_argument("--save", type=Path)
    return parser


def run(parser, args, count, block, display, example):
    if args.example is not None:
        if not 0 <= args.example < count or args.save:
            parser.error(f"use --example 0..{count - 1} without --save")
        example(args.example)
        return
    if args.workers < 1 or (args.save and args.save.exists()):
        parser.error("use positive --workers and a new path for --save")
    if args.workers == 1:
        records = [r for i in range(count) for r in block(i)]
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as workers:
            records = [r for rows in workers.map(block, range(count)) for r in rows]
    display(records)
    if args.save:
        with args.save.open("x", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(field.name for field in fields(records[0]))
            writer.writerows(map(astuple, records))
