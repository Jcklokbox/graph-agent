"""An apparently irrelevant bit may matter. Omit it or keep it?

From development/: python -m eval.scripts.revision_transfer --example 0
"""

from dataclasses import dataclass, replace
from itertools import product
from statistics import mean

from eval.scripts.quiet_probe import paired
from eval.scripts.revision_blind import TRIALS, Informed, Tape, episode
from eval.scripts.revision_probe import main

N = 24
POLICIES = ("separate", "informed", "informed-local", "share")
WORLDS = ("common", "opposite")


@dataclass(frozen=True)
class Result:
    tape: int
    world: str
    policy: str
    reward: int
    correct: int
    early: int
    late: int
    omission: float


def scene(i, w, start):
    tape = Tape(i, start=start)
    if w == "opposite":
        # Identical sensory inputs, but the varying bit at the choice
        # now reverses the association. Pooling over it is destructive.
        j = tape.key[2]
        tape.rounds = [replace(r, target=r.target ^ r.frames[-1][j]) for r in tape.rounds]
    return tape


def informed(i, w, p, tape):
    rates = {}
    reward = correct = early = late = 0
    for t, r in enumerate(tape.rounds[:-1]):
        key = r.frames[-1] if p == "informed-local" else None
        if key not in rates:
            rates[key] = Informed(tape.seed + len(rates))
        model = rates[key]
        u = model.choose(r.cue)
        hit = u == r.target
        y = int(r.coins[-1] < (0.85 if hit else 0.15))
        model.update(r.cue, u, y)
        reward += y
        correct += hit
        early += hit * any(c <= t < c + 24 for c in tape.cuts)
        late += hit * any(c - 32 <= t < c for c in (*tape.cuts, TRIALS))
    return Result(i, w, p, reward, correct, early, late, -1.0)


def trial(i, w, p, start=1570000, trace=False):
    tape = scene(i, w, start)
    if p in ("informed", "informed-local"):
        return informed(i, w, p, tape)
    prob = []

    def record(f, k):
        prob.append(f.context[k][1 + tape.key[2]])

    r = episode(
        i, tape, "mapped", "events", trace=trace, share=p == "share", audit=record if p == "share" else None
    )
    if p == "share" and len(prob) != 96:
        raise AssertionError("The diagnostic must cover the last 32 positions in three phases")
    return Result(i, w, p, r.reward, r.correct, r.early, r.late, mean(prob) if prob else -1.0)


def block(i):
    return [trial(i, w, p) for w, p in product(WORLDS, POLICIES)]


def display(rows):
    by_key = {(r.tape, r.world, r.policy): r for r in rows}
    keys = set(product(range(N), WORLDS, POLICIES))
    if len(rows) != len(keys) or set(by_key) != keys:
        raise ValueError("Missing or repeated projection run")
    print("Reward at choice; correct overall, first 24 after change, last 32 per phase.")
    for w in WORLDS:
        for p in POLICIES:
            group = [by_key[i, w, p] for i in range(N)]
            scores = [
                mean(getattr(r, k) for r in group) / length
                for k, length in [("reward", TRIALS), ("correct", TRIALS), ("early", 48), ("late", 96)]
            ]
            print(f"{w:8} {p:15}", *(f"{v:.4f}" for v in scores))
            if p == "share":
                print(
                    f"  Late conditional weight on dropping the varying bit: {mean(r.omission for r in group):.4f}"
                )
            else:
                d = [(by_key[i, w, "share"].reward - by_key[i, w, p].reward) / TRIALS for i in range(N)]
                print(
                    f"  reward share - {p}: {paired(d)}, {sum(x > 0 for x in d)} wins / {sum(x == 0 for x in d)} ties"
                )


def example(i):
    for w in WORLDS:
        print(trial(i, w, "share", trace=True))


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
