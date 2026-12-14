"""Try the integrated policy or read the frozen scorecards without starting a trial."""

import argparse
import json
from pathlib import Path

from occasion.crossing import CrossingAgent
from occasion.demo import main as example
from occasion.supported import SupportedAgent


def card(root):
    for title, folder, group in (
        ("Remembered sign", "books", "dynamic"),
        ("Transfer", "relay", "all"),
        ("Repair", "holdout", "all"),
    ):
        data = json.loads((root / folder / "summary.json").read_bytes())
        scores = data["scores"][group]
        print(f"{title}: earned / 100, equal weights; see the plan for the groups.")
        for method, item in sorted(scores.items(), key=lambda pair: -pair[1]["earned"]["mean"]):
            reward = item["earned"]["mean"]
            print(f"  {method:<13} {reward:7.3f}")
        tests = data["tests"]
        print(f"  Conditions met: {sum(tests.values())}/{len(tests)}")
        for k in tests:
            if not tests[k]:
                print(f"  Missed: {k}")
        print()
    print("Different questions and scales. Do not compare values across panels.")
    print("Stored summaries, not a new run. Use the verification commands in START-HERE.txt.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--scores", type=Path, metavar="ROOT", help="read all three stored reports under ROOT"
    )
    options.add_argument("--crossing", action="store_true", help="show the earlier failed transfer instead")
    args = parser.parse_args()
    if args.scores is not None:
        card(args.scores)
    else:
        example(CrossingAgent if args.crossing else SupportedAgent)


if __name__ == "__main__":
    main()
