"""Two-feature rules and a pair of initially indistinguishable histories.

From development/: python -m eval.scripts.quiet_interactions --example 0
"""

import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from eval.behavior import arguments, run
from eval.scripts.quiet_probe import paired
from eval.scripts.quiet_transfer import NOVEL, TRAIN, N, Tape, Trial, actor, episode, inspect

WORLDS = ("cue", "pair", "gate", "left", "right")
POLICIES = ("exact", "bit", "pairs")


class Challenge(Tape):
    def __init__(self, i, *, aliases=False, start=844800):
        super().__init__(i, start)
        if aliases:
            # Two bits agree throughout training and disagree thereafter.
            rng = Random(start + 12000 + i)
            for t, item in enumerate(self.trials):
                c = rng.randrange(2)
                source = self.frame(0, c, c ^ int(t >= TRAIN), rng.randrange(2))
                self.trials[t] = Trial(source, item.target, item.dummy, item.luck)

    def polarity(self, world, source):
        _, c, d, _ = self.order
        if world in ("left", "right"):
            index = c if world == "left" else d
            return source[index] ^ self.mask[index] ^ self.reverse
        if world == "gate":
            # One exceptional input combination. Which physical bits are
            # positive is randomized by the tape's independent masks.
            return self.reverse ^ ((source[c] ^ self.mask[c]) & (source[d] ^ self.mask[d]))
        return super().polarity(world, source)


@dataclass(frozen=True)
class Result:
    tape: int
    world: str
    policy: str
    known: float
    unseen: float
    mse: float
    weight: float
    after: float
    train: int
    novel: int
    buys: int


def trial(i, tape, w, p, explain=False):
    live = actor(tape, p)
    history = []
    row = episode(i, tape, w, p, explain, agent=live, history=history)
    held = sorted({step.source for step in tape.trials[TRAIN:-1]})
    _, end, _ = inspect(live, tape, w, held)
    return Result(
        i,
        w,
        p,
        row.seen,
        row.unseen,
        row.unseen_error,
        row.cue_weight,
        end,
        row.train,
        row.novel,
        row.novel_buys,
    ), history


def verify_twins(left, right):
    a, x = left
    b, y = right
    stop = next((t for t in range(TRAIN, len(x)) if x[t][0]), len(x))
    if x[:stop] != y[:stop] or (stop < len(x) and (not y[stop][0] or x[stop][1] == y[stop][1])):
        raise AssertionError("The worlds must agree until the first distinguishing purchase")
    if abs(a.unseen + b.unseen - 1) > 1e-10:
        raise AssertionError("The same trained memory cannot distinguish the two readings")


def block(i):
    regular = Challenge(i)
    aliases = Challenge(i, aliases=True)
    records = []
    for p in POLICIES:
        for w in WORLDS[:3]:
            records.append(trial(i, regular, w, p)[0])
        left = trial(i, aliases, "left", p)
        right = trial(i, aliases, "right", p)
        verify_twins(left, right)
        records.extend((left[0], right[0]))
    return records


def display(rows):
    by_key = {(r.tape, r.world, r.policy): r for r in rows}
    keys = set(product(range(N), WORLDS, POLICIES))
    if set(by_key) != keys or len(keys) != len(rows):
        raise ValueError("Missing or repeated interaction trial")
    print("Frozen decoding on known, held-out; held-out MSE; after 64; training and novel return, buy rate.")
    for w in WORLDS:
        for p in POLICIES:
            group = [by_key[i, w, p] for i in range(N)]

            def avg(field, group=group):
                return mean(getattr(r, field) for r in group)

            print(
                f"{w:6} {p:6} {avg('known'):.3f} {avg('unseen'):.3f} {avg('mse'):.4f} "
                f"{avg('after'):.3f} {avg('train') / TRAIN:.4f} {avg('novel') / NOVEL:.4f} "
                f"{avg('buys') / NOVEL:.3f}"
            )
        for p in POLICIES[:-1]:
            delta = [(by_key[i, w, "pairs"].novel - by_key[i, w, p].novel) / NOVEL for i in range(N)]
            print(f"  novel: pairs - {p}: {paired(delta)}")


def example(i):
    tape = Challenge(i)
    for p in POLICIES:
        print(trial(i, tape, "pair", p, True)[0])


def read(path):
    with path.open(newline="") as src:
        return [
            Result(**{k: Result.__annotations__[k](v) for k, v in row.items()}) for row in csv.DictReader(src)
        ]


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--read", type=Path)
    args = parser.parse_args()
    if args.read:
        if args.example is not None or args.save:
            parser.error("use --read alone")
        display(read(args.read))
    else:
        run(parser, args, N, block, display, example)
