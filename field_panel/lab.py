"""Time local commands, or reject an idea on a narrow exposed comparison. See LAB.md."""

import argparse
import math
import sys
from pathlib import Path

from field_panel import watch
from field_panel.run import ACTORS
from field_panel.screen import DEV, TABLES, check_actor, losses
from field_panel.worlds import BUNDLES, TASKS, Tape


def rule(args):
    if not args.candidate:
        if (
            args.target
            or args.guard
            or args.gain is not None
            or args.loss is not None
            or args.skill_loss is not None
            or args.pairs is not None
            or args.against
            or args.replicate
        ):
            raise ValueError("A comparison needs --candidate")
        return None
    if not args.target or not args.guard or args.guard == args.target:
        raise ValueError("Choose distinct --target and --guard")
    if args.gain is None or args.loss is None or not (0 < args.gain <= 100 and 0 <= args.loss <= 100):
        raise ValueError("Set --gain in (0, 100] and --loss in [0, 100] before running")
    if args.skill_loss is not None and not 0 <= args.skill_loss <= 100:
        raise ValueError("Set --skill-loss in [0, 100] percentage points")
    if "v60" in [args.candidate, *args.against] and args.against:
        raise ValueError("Do not mix the historical source tree with extra actors; use separate workers")
    if args.replicate and (args.candidate not in ACTORS or args.against):
        raise ValueError("Replication uses only archived actors and the two frozen tables")
    against = [*TABLES, *args.against]
    if len(set(against + [args.candidate])) != len(against) + 1:
        raise ValueError("Use distinct actors; both simple tables are included automatically")
    for actor in [args.candidate, *against]:
        check_actor(actor)
    return {
        "candidate": args.candidate,
        "against": against,
        "pairs": args.pairs or 3,
        "target": args.target,
        "guard": args.guard,
        "gain": args.gain,
        "loss": args.loss,
        "skill_loss": args.skill_loss,
        "cohort": "first" if args.replicate else DEV,
    }


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    tasks = cli.add_subparsers(dest="action", required=True)
    old = tasks.add_parser("losses", help="rank losses on already published action traces")
    old.add_argument("candidate", choices=ACTORS)
    old.add_argument("reference", choices=ACTORS)
    start = tasks.add_parser("start", help="open a wall budget; optionally declare a stop rule before coding")
    run = tasks.add_parser("run", help="run one local command; put -- before its argv")
    probe = tasks.add_parser("probe", help="run or resume the declared screen under the same deadline")
    status = tasks.add_parser("status", help="show timings, receipts and first completed comparison")
    for p in (start, run, probe, status):
        p.add_argument("folder", type=Path)
        if p is not status:
            p.add_argument("--seconds", type=float, required=True, help="session budget (start) or job limit")
    start.add_argument("--candidate", help="named panel actor or trusted checkout module:factory")
    start.add_argument("--against", action="append", default=[], help="extra opponent, e.g. an ablation")
    start.add_argument(
        "--pairs", type=int, choices=range(1, BUNDLES + 1), help="development bundles (default: 3)"
    )
    start.add_argument("--target", choices=TASKS)
    start.add_argument("--guard", choices=TASKS)
    start.add_argument("--gain", type=float, help="minimum live and 50:50 gain per 100 decisions")
    start.add_argument("--loss", type=float, help="maximum mean loss per other branch per 100 decisions")
    start.add_argument("--skill-loss", type=float, help="also bound post-challenge accuracy drops in pp")
    start.add_argument(
        "--replicate", action="store_true", help="check old traces exactly; not a new experiment"
    )
    run.add_argument("--stage", required=True)
    probe.add_argument("--profile", action="store_true", help="profile newly evaluated candidate lives only")
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--") if "--" in argv else len(argv)
    args = cli.parse_args(argv[:split])
    command = argv[split + 1 :]
    if bool(command) != (args.action == "run"):
        cli.error("Use -- COMMAND only with run")
    if hasattr(args, "seconds") and (not math.isfinite(args.seconds) or args.seconds <= 0):
        cli.error("Use a positive finite wall time")
    try:
        if args.action == "losses":
            losses(args.candidate, args.reference)
        elif args.action == "start":
            watch.begin(args.folder, args.seconds, rule(args))
            watch.status(args.folder)
        elif args.action == "status":
            watch.status(args.folder)
            trial = watch.read(args.folder / "plan.json")["rule"]
            if trial:
                tasks = [trial["target"], trial["guard"]]
                lives = sum(len(Tape(trial["cohort"], 0, t).branches) for t in tasks) * trial["pairs"]
                actors = 1 if trial["cohort"] == "first" else 1 + len(trial["against"])
                print(f"Life files {len(list((args.folder / 'cells').glob('*.json')))}/{lives * actors}")
        elif args.action == "run":
            return watch.run(args.folder, args.stage, args.seconds, command)
        else:
            if not watch.read(args.folder / "plan.json")["rule"]:
                raise ValueError("No comparison declared at start")
            mode = "profile" if args.profile else "normal"
            child = [sys.executable, "-m", "field_panel.screen", mode]
            return watch.run(args.folder, "probe", args.seconds, child, probe=True)
    except BlockingIOError:
        cli.error("An attempt is already active in this directory")
    except (OSError, ValueError, KeyError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
