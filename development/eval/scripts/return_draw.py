"""What if the same event learner sampled its current reward beliefs?

From development/: python -m eval.scripts.return_draw --example 0
"""

from itertools import product
from pathlib import Path
from statistics import mean

from eval.scripts.quiet_probe import paired
from eval.scripts.return_together import POLICIES as PREVIOUS
from eval.scripts.return_together import START, WORLDS, N, Result, pair
from eval.scripts.revision_blind import TRIALS, Tape
from eval.scripts.revision_probe import main, read

HISTORY = Path(__file__).resolve().parents[2] / "results/return/together.csv"
POLICIES = (*PREVIOUS, "sample")


def sample(i):
    return pair(i, "sample", Tape(i, start=START))


def block(i):
    return [r for r in read(HISTORY, Result) if r.tape == i] + sample(i)


def display(rows):
    by_key = {(r.tape, r.policy, r.world): r for r in rows}
    keys = set(product(range(N), POLICIES, WORLDS))
    if len(rows) != len(keys) or set(by_key) != keys:
        raise ValueError("Missing or repeated life")
    print(
        "Post-fork immediate correct (steady, better), first 48 (better), no try, delayed (steady, better)."
    )
    for p in POLICIES:
        steady = [by_key[i, p, "steady"] for i in range(N)]
        better = [by_key[i, p, "better"] for i in range(N)]
        for r in steady + better:
            ref = by_key[r.tape, "season", "steady"]
            if r.steps != ref.steps or r.post != ref.post or r.post < 48:
                raise ValueError("Mismatched opportunities")
        print(
            f"{p:10} {mean(a.direct / a.post for a in steady):.4f} {mean(b.direct / b.post for b in better):.4f} "
            f"{mean(b.first for b in better) / 48:.4f} {sum(b.first == 0 for b in better)}/{N}, "
            f"{mean(a.delayed for a in steady) / TRIALS:.4f} {mean(b.delayed for b in better) / TRIALS:.4f}"
        )
        advantage = [0.15 * (a.direct + b.direct - a.post) / a.post for a, b in zip(steady, better)]
        print(f"  Improvement over twin-blind allocation {paired(advantage)} per post-fork immediate choice")
    print("Sample minus control: lifetime reward per step, paired SE.")
    for p in ("season", "off", "informed"):
        d = [
            [
                (by_key[i, "sample", w].earned - by_key[i, p, w].earned) / by_key[i, p, w].steps
                for i in range(N)
            ]
            for w in WORLDS
        ]
        mix = list(map(mean, zip(*d)))
        print(
            f"{p:10} balanced {paired(mix)} ({sum(x > 0 for x in mix)} wins, {sum(x == 0 for x in mix)} ties), "
            f"steady {paired(d[0])}, better {paired(d[1])}"
        )


def example(i):
    print(*sample(i), sep="\n")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
