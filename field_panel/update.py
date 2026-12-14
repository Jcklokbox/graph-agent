"""Reuse unchanged comparators, or compare successive releases on the same tapes."""

import argparse
from pathlib import Path
from sys import version

from field_panel.metrics import interval
from field_panel.report import FIRST, FREEZE, files_for, read
from field_panel.run import ACTORS, write_once


def stage(previous, change, out, freeze):
    # Source verification is deliberately skipped for *changed* entries only.
    records, report = read(previous)
    for k, data in records.items():
        if k not in change:
            if data["id"]["python"] != version.split()[0]:
                raise ValueError("Python changed; run all controllers")
            files_for(k, data["id"]["sources"], freeze.resolve())
    out.mkdir(parents=True, exist_ok=False)
    for k, data in records.items():
        if k in change:
            continue
        for n, rows in data["blocks"].items():
            write_once(
                out / f"{k}-{int(n):02}.json", {"identity": data["id"], "bundle": int(n), "rows": rows}
            )
    print("New raw directory:", out)
    print("Rerun:", *change, "with --cohort", report["cohort"])


def compare(old, new):
    if (old["panel"], old["cohort"]) != (new["panel"], new["cohort"]):
        raise ValueError("These are not paired trials")
    print("Actor      Change in earned reward/100 [paired 95%]    passes  guards  numeric")
    for k in ACTORS:
        a, b = old["actors"][k], new["actors"][k]
        x, l, h = interval([y - x for x, y in zip(a["observations"], b["observations"], strict=True)])
        print(
            f"{k:10} {x:+6.2f} [{l:+6.2f}, {h:+6.2f}]"
            f"                     {a['coverage']}->{b['coverage']}"
            f"    {a['guards']}->{b['guards']}     {a['numeric_guards']}->{b['numeric_guards']}"
        )
        for task, u in a["scores"].items():
            v = b["scores"][task]
            if u != v:
                print(
                    f"  {task:10} B {100 * u['b']:4.1f}->{100 * v['b']:4.1f}%  "
                    f"failed {''.join(u['failed']) or '-'} -> {''.join(v['failed']) or '-'}"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=FIRST)
    pars = parser.add_mutually_exclusive_group(required=True)
    pars.add_argument("--stage", type=Path, help="New directory for unchanged raw records")
    pars.add_argument("--compare", type=Path, help="New sealed results directory")
    parser.add_argument("--change", nargs="+", choices=list(ACTORS))
    parser.add_argument("--freeze", type=Path, default=FREEZE)
    args = parser.parse_args()
    if args.stage:
        if not args.change:
            parser.error("Name every changed actor with --change")
        stage(args.previous, args.change, args.stage, args.freeze)
    elif args.change:
        parser.error("--change is only for staging")
    else:
        compare(read(args.previous)[1], read(args.compare)[1])


if __name__ == "__main__":
    main()
