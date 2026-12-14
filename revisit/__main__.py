"""Run from the checkout, no package installation needed."""

import argparse
from pathlib import Path

from revisit.lives import SETS, TASKS, N, play, tape
from revisit.scoring import pack, score
from revisit.track import ACTORS, PART, factory, run


def demo(family, number):
    game = tape("practice", number, family)
    decisions = []
    hold = play(game, factory("revisit"), False)
    live = play(game, factory("revisit"), True, observe=lambda t, who, a: decisions.append(who.last_decision))
    result = score(game, pack(hold + live))
    n = len(decisions)
    print(f"Practice only: {family} #{number}. Hidden boundary after {game.cut} of {n} paid choices.")
    for t, decision in enumerate(decisions):
        if decision.recheck:
            print(f"First choice reversed by the explicit age premium (step {t + 1}, before feedback):")
            print(decision.explain())
            break
    else:
        print("No strict reversal by the explicit age premium in this life.")
    start = game.cut + result["delay"]
    print(
        f"First paid test after the boundary: step {start + 1}."
        if start < n
        else "No paid test after the boundary."
    )
    print(f"Actually earned: {hold[1].count('1')}/{n} unchanged, {live[1].count('1')}/{n} improved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")
    example = sub.add_parser("demo", help="unscored sample decision")
    example.add_argument("family", choices=TASKS, nargs="?", default="plain")
    example.add_argument("number", type=int, choices=range(N), nargs="?", default=0)
    launch = sub.add_parser("run", help="simulate or resume paid pairs; full comparison is not a smoke test")
    launch.add_argument("folder", type=Path)
    launch.add_argument("--actors", choices=ACTORS, nargs="+", default=ACTORS)
    launch.add_argument("--sets", choices=(*SETS, "practice"), nargs="+", default=tuple(SETS))
    launch.add_argument("--blocks", type=int, default=N // PART)
    launch.add_argument("--jobs", type=int, default=1)
    report = sub.add_parser("report", help="verify the complete ledger and score it without rerunning actors")
    report.add_argument("folder", type=Path)
    report.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.command == "run":
        run(args.folder, args.actors, args.sets, args.jobs, args.blocks)
    elif args.command == "report":
        from revisit.report import report

        report(args.folder, args.json)
    elif args.command == "demo":
        demo(args.family, args.number)
    else:
        demo("plain", 0)


if __name__ == "__main__":
    main()
