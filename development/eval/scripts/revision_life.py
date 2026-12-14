"""Did revision improve a former failure without breaking other choices?

From development/: python -m eval.scripts.revision_life --example 0
"""

from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean

from eval.scripts.quiet_life import ROLES, TRIPS, Life, N, Segment, episode
from eval.scripts.quiet_probe import paired
from eval.scripts.revision_probe import actor, main, read

POLICIES = ("paths", "fixed", "fade", "revise")
HISTORY = Path(__file__).resolve().parents[2] / "results/quiet/life.csv"


def reference(i):
    return [replace(r, policy="paths") for r in read(HISTORY, Segment) if r.tape == i and r.policy == "pairs"]


def trial(i, p, start=892800):
    tape = Life(i, start=start)
    return episode(i, tape, p, agent=actor(4, tape.seed, p))


def block(i):
    old = reference(i)
    if i == 0 and old != trial(i, "paths"):
        raise AssertionError("Previous reference did not replay")
    return old + [r for p in POLICIES[1:] for r in trial(i, p)]


def summary(rows, labels, size=N):
    keys = set(product(range(size), labels, ROLES, (0, 1)))
    data = {(r.tape, r.policy, r.role, r.changed): r for r in rows}
    if set(data) != keys or len(keys) != len(rows):
        raise ValueError("Missing or repeated life segment")
    for i, p, role, after in keys:
        if data[i, p, role, after].visits != data[i, labels[0], role, after].visits:
            raise ValueError("Unmatched life")
    print("Return per encounter. Per role: reward, correct choice or buy rate, paid accuracy.")
    scores = {}
    for p in labels:
        for i in range(size):
            group = [data[i, p, r, s] for r, s in product(ROLES, (0, 1))]
            if sum(r.visits for r in group) != TRIPS:
                raise ValueError("Incomplete history")
            scores[i, p] = sum(r.earned for r in group) / TRIPS
        print(f"{p:10} {mean(scores[i, p] for i in range(size)):.4f}")
        for role, after in product(ROLES, (0, 1)):
            group = [data[i, p, role, after] for i in range(size)]
            visits = sum(r.visits for r in group)
            count = sum(r.selected for r in group)
            use = (
                f"{sum(r.successes for r in group) / count:.3f}"
                if count and role in ("cue", "dormant")
                else "-"
            )
            print(
                f"  {role:7} {after} {sum(r.earned for r in group) / visits:.3f} {count / visits:.3f} {use}"
            )
    for p in labels[:-1]:
        winner = labels[-1]
        diff = [scores[i, winner] - scores[i, p] for i in range(size)]
        print(
            f"  {winner} - {p}: {paired(diff)}, {sum(x > 0 for x in diff)} wins / {sum(x == 0 for x in diff)} ties"
        )
        for role in ROLES:
            # Contribution to lifetime return in the original overall units.
            d = [
                sum(data[i, winner, role, j].earned - data[i, p, role, j].earned for j in (0, 1)) / TRIPS
                for i in range(size)
            ]
            print(f"    {role:7} {paired(d)}")
        d = [
            (data[i, winner, "direct", 1].selected - data[i, p, "direct", 1].selected)
            / data[i, p, "direct", 1].visits
            for i in range(size)
        ]
        print(f"    direct post-choice frequency, paired by life {paired(d)}")


def display(rows):
    summary(rows, POLICIES)


def example(i):
    for r in trial(i, "revise"):
        print(r)


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Segment)
