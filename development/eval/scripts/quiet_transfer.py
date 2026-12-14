"""On reaching the same place, does any earlier observation still matter?

From development/: python -m eval.scripts.quiet_transfer --example 0
"""

import csv
from dataclasses import dataclass
from itertools import permutations, product
from pathlib import Path
from random import Random
from statistics import mean

from eval.behavior import arguments, run
from eval.scripts.quiet_knowledge import measure
from eval.scripts.quiet_probe import paired
from research.origin_agent import OriginAgent
from research.response_agent import ResponseAgent

N, TRAIN, NOVEL = 24, 384, 64
ORDERS = tuple(permutations(range(4)))
POLICIES = ("pooled", "exact", "bit")
WORLDS = ("flat", "cue", "pair", "dummy")


@dataclass(frozen=True)
class Trial:
    source: tuple[int, ...]
    target: int
    dummy: int
    luck: float


class Tape:
    """Phase, relevant bit and two other bits in a different order on every tape."""

    def __init__(self, i, start=816000):
        self.order = ORDERS[i % 24]
        self.paid, self.reverse = i % 2, i // 2 % 2
        rng = Random(start + i)
        self.seed = rng.getrandbits(64)
        self.mask = tuple(rng.randrange(2) for _ in range(4))
        self.junction = self.frame(1, 0, 0, 0)
        self.trials = []
        for t in range(TRAIN + NOVEL + 1):
            c, d, e = (rng.randrange(2) for _ in range(3))
            if t >= TRAIN:
                d, e = 1, 1
            elif d:
                e = 0
            self.trials.append(
                Trial(self.frame(0, c, d, e), rng.randrange(2), rng.randrange(2), rng.random())
            )

    def frame(self, *bits):
        out = [0] * 4
        for position, bit in zip(self.order, bits):
            out[position] = bit ^ self.mask[position]
        return tuple(out)

    def polarity(self, world, source):
        _, c, d, _ = self.order
        if world == "flat":
            return self.reverse
        if world == "cue":
            return self.reverse ^ source[c]
        if world == "pair":
            return self.reverse ^ source[c] ^ source[d]
        if world == "dummy":
            return 0
        raise ValueError(world)


def actor(tape, policy):
    if policy == "pooled":
        return ResponseAgent(4, tape.seed)
    if policy not in ("exact", "bit", "pairs"):
        raise ValueError(policy)
    return OriginAgent(4, tape.seed, exact=policy == "exact", pairs=policy == "pairs")


def inspect(agent, tape, world, origins):
    scores = []
    for source in origins:
        f = agent._forecast(tape.junction, tape.paid, source=source)
        scores.append(measure(f.mean, tape.polarity(world, source), world != "dummy"))
    return [mean(col) for col in zip(*scores)]


@dataclass(frozen=True)
class Transfer:
    tape: int
    world: str
    policy: str
    train: int
    late: int
    late_buys: int
    seen: float
    unseen: float
    unseen_error: float
    cue_weight: float
    novel: int
    novel_buys: int
    novel_use: int


def episode(i, tape, world, policy, explain=False, *, agent=None, history=None):
    a = actor(tape, policy) if agent is None else agent
    x = (*tape.trials[0].source, 0.5)
    train = late = late_buys = novel = buys = uses = 0
    for t, trial in enumerate(tape.trials[:-1]):
        if t == TRAIN - 1:
            # Even the next frame entering via learn() is still in support.
            in_support = sorted({item.source for item in tape.trials[:TRAIN]})
            held = sorted({item.source for item in tape.trials[TRAIN:-1]})
            _, seen, _ = inspect(a, tape, world, in_support)
            error, unseen, _ = inspect(a, tape, world, held)
            weight = 0.0
            if policy in ("bit", "pairs"):
                f = a._forecast(tape.junction, tape.paid, source=held[0])
                weight = f.weights[tape.order[1] + 1]
                if policy == "pairs" and world in ("pair", "gate"):
                    c, d = sorted(tape.order[1:3])
                    weight = f.weights[f.basis.index(f"bits {c},{d}")]
                if explain:
                    inputs = tape.order[1:3] if world in ("pair", "gate") else tape.order[1:2]
                    print(f"Before any novel experience; diagnostic inputs {inputs}, paid {tape.paid}")
                    print(f.explain())
                    for source in held:
                        g = a._forecast(tape.junction, tape.paid, source=source)
                        print(source, "loss0,loss1,win0,win1:", tuple(round(p, 3) for p in g.mean))
        pay = a.step(x) == tape.paid
        signal = trial.dummy if world == "dummy" else trial.target ^ tape.polarity(world, trial.source)
        r = signal if pay else int(trial.luck < 0.7)
        y = (*tape.junction, r)
        a.learn(y)
        answer = a.step(y)
        z = int(answer == trial.target)
        x = (*tape.trials[t + 1].source, z)
        a.learn(x)
        if history is not None:
            history.append((pay, r, answer, z))
        if t < TRAIN:
            train += r + z
            if t >= TRAIN - NOVEL:
                late += r + z
                late_buys += pay
        else:
            novel += r + z
            buys += pay
            uses += pay * z
    return Transfer(i, world, policy, train, late, late_buys, seen, unseen, error, weight, novel, buys, uses)


def block(i):
    tape = Tape(i)
    return [episode(i, tape, w, p) for w in WORLDS for p in POLICIES]


def display(rows):
    by_key = {(r.tape, r.world, r.policy): r for r in rows}
    keys = set(product(range(N), WORLDS, POLICIES))
    if set(by_key) != keys or len(keys) != len(rows):
        raise ValueError("Missing or repeated transfer trial")
    print(
        "Reward/trip: train, late; frozen accuracy on training support vs held out; MSE; bit weight; new reward, buys, paid use."
    )
    for w in WORLDS:
        for p in POLICIES:
            group = [by_key[i, w, p] for i in range(N)]

            def avg(field, group=group):
                return mean(getattr(r, field) for r in group)

            paid = sum(r.novel_buys for r in group)
            uses = sum(r.novel_use for r in group)
            print(
                f"{w:6} {p:6} {avg('train') / TRAIN:.4f} {avg('late') / NOVEL:.4f} "
                f"{avg('seen'):.3f} {avg('unseen'):.3f} {avg('unseen_error'):.4f} "
                f"{avg('cue_weight'):.3f} {avg('novel') / NOVEL:.4f} {paid / (N * NOVEL):.3f} "
                f"{uses / paid if paid else float('nan'):.3f}"
            )
        for p in POLICIES[:-1]:
            delta = [(by_key[i, w, "bit"].novel - by_key[i, w, p].novel) / NOVEL for i in range(N)]
            print(f"  novel: bit - {p}: {paired(delta)}")


def example(i):
    tape = Tape(i)
    for p in POLICIES:
        print(episode(i, tape, "cue", p, True))


def read(path):
    with path.open(newline="") as src:
        return [
            Transfer(**{k: Transfer.__annotations__[k](v) for k, v in row.items()})
            for row in csv.DictReader(src)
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
