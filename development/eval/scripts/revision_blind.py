"""What remains of a cue at a variable distance, when its meaning can change?

From development/: python -m eval.scripts.revision_blind --example 0
"""

from dataclasses import dataclass, replace
from itertools import product
from random import Random
from statistics import mean

from eval.scripts.quiet_probe import paired
from eval.scripts.revision_probe import main
from research.event_agent import EventAgent, Registers
from research.revision_agent import RevisionAgent

N, TRIALS = 24, 320
POLICIES = ("revise", "last", "informed", "events")
WORLDS = ("mapped", "null")


class LastRead(Registers):
    """Same number and priors of questions, but no selective storage."""

    last = None

    def observe(self, x):
        self.last = x

    def read(self, source=None):
        frame = self.last if source is None else source
        return tuple(None if frame is None else frame[j] for _, _, j in self.questions)


class LastAgent(EventAgent):
    registers = LastRead


class Informed:
    """Knows the correct cue value and choice times, not its meaning or switches."""

    def __init__(self, seed):
        self.rng = Random(seed)
        self.counts = [(0.0, 0.0)] * 4

    def choose(self, cue):
        a, b = [(w + 0.5) / (n + 1) for w, n in self.counts[2 * cue : 2 * cue + 2]]
        return self.rng.randrange(2) if a == b else int(b > a)

    def update(self, cue, a, y):
        for j, (w, n) in enumerate(self.counts):
            observed = 2 * cue + a == j
            self.counts[j] = 0.95 * w + observed * y, 0.95 * n + observed


@dataclass(frozen=True)
class Round:
    cue: int
    target: int
    unrelated: int
    frames: tuple[tuple[int, ...], ...]
    coins: tuple[float, ...]


class Tape:
    def __init__(self, i, start=1500000):
        rng = Random(start + i)
        self.seed = rng.randrange(2**32)
        order = rng.sample(range(3), k=3)
        mask = rng.choices(range(2), k=3)

        def encode(*bits):
            return tuple(bits[j] ^ mask[l] for l, j in enumerate(order))

        tag, payload = order.index(0), order.index(2)
        self.key = (tag, 1 - mask[tag], payload)
        self.hidden_mask = mask[payload]
        self.cuts = (rng.randint(92, 124), rng.randint(200, 232))
        reverse = rng.randrange(2)
        self.rounds = []
        for t in range(TRIALS + 1):
            cue = rng.randrange(2)
            target = cue ^ reverse ^ (t >= self.cuts[0]) ^ (t >= self.cuts[1])
            unrelated = rng.randrange(2)
            frames = [encode(1, 0, cue)]
            for _ in range(rng.randint(1, 4)):
                frames.append(encode(0, 0, rng.randrange(2)))
            frames.append(encode(0, 1, rng.randrange(2)))
            self.rounds.append(
                Round(cue, target, unrelated, tuple(frames), tuple(rng.random() for _ in frames))
            )


@dataclass(frozen=True)
class Result:
    tape: int
    world: str
    policy: str
    reward: int
    correct: int
    early: int
    late: int
    long: int
    long_correct: int
    credit: float
    sensitive: int


def episode(i, tape, world, p, *, trace=False, share=False, audit=None):
    if p == "informed":
        a = None
    elif p == "events":
        a = EventAgent(3, tape.seed, share=share)
    else:
        a = {"revise": RevisionAgent, "last": LastAgent}[p](3, tape.seed)
    foil = Informed(tape.seed) if a is None else None
    x = (*tape.rounds[0].frames[0], 0.5)
    earned = correct = early = late = far = long_hits = sensitive = 0
    credit = 0.0
    for t, r in enumerate(tape.rounds[:-1]):
        goal = r.target if world == "mapped" else r.unrelated
        for j, frame in enumerate(r.frames):
            choice = j == len(r.frames) - 1
            if a is None:
                if not choice:
                    continue
                u = foil.choose(r.cue)
            else:
                if x[:-1] != frame:
                    raise AssertionError("Skipped real observation")
                u = a.step(x)
            if choice:
                hit = u == goal
                y = int(r.coins[j] < (0.85 if hit else 0.15))
                earned += y
                correct += hit
                near = any(c <= t < c + 24 for c in tape.cuts)
                end = any(c - 32 <= t < c for c in (*tape.cuts, TRIALS))
                early += near * hit
                late += end * hit
                far += j >= 4
                long_hits += hit * (j >= 4)
                if p == "events":
                    f = a.last_decision.offer.current
                    k = f.questions.index(tape.key)
                    if f.readings[k] != (r.cue ^ tape.hidden_mask):
                        raise AssertionError("Wrong stored observation")
                    # Private analysis only. Flip a single register read in
                    # the frozen explanation, not in the live controller.
                    alt = list(f.readings)
                    alt[k] ^= 1
                    counter = replace(f, readings=tuple(alt))
                    offset = 2 * x[-1]
                    m, n = f.mean[offset : offset + 2]
                    g, h = counter.mean[offset : offset + 2]
                    if end:
                        if audit is not None:
                            audit(f, k)
                        credit += f.weights[k + 2]
                        sensitive += (m - n) * (g - h) < 0
                    if trace and t in (tape.cuts[0] - 1, tape.cuts[0], tape.cuts[0] + 22, TRIALS - 1):
                        print(f"choice {t}, delay {j - 1}; {f.describe(k)}")
                        print(
                            f"  now {m:.3f}/{n:.3f}; flipped {g:.3f}/{h:.3f}; chose {u}, best {goal}, earned {y}"
                        )
            else:
                y = int(r.coins[j] < 0.5)
            if a is not None:
                destination = tape.rounds[t + 1].frames[0] if choice else r.frames[j + 1]
                x = (*destination, y)
                a.learn(x)
            else:
                foil.update(r.cue, u, y)
    if a is not None and a.motion.events != sum(len(r.frames) for r in tape.rounds[:-1]):
        raise AssertionError("Missing or repeated feedback")
    return Result(i, world, p, earned, correct, early, late, far, long_hits, credit / 96, sensitive)


def block(i):
    tape = Tape(i)
    return [episode(i, tape, w, p) for w, p in product(WORLDS, POLICIES)]


def display(rows):
    by_key = {(r.tape, r.world, r.policy): r for r in rows}
    keys = set(product(range(N), WORLDS, POLICIES))
    if len(rows) != len(keys) or set(by_key) != keys:
        raise ValueError("Missing or repeated run")
    print("Reward at choice, correct overall, first 24 after remap, last 32 per phase, 3-4 distractors.")
    for w in WORLDS:
        for p in POLICIES:
            group = [by_key[i, w, p] for i in range(N)]
            scores = [
                mean(getattr(r, k) for r in group) / length
                for k, length in [("reward", TRIALS), ("correct", TRIALS), ("early", 48), ("late", 96)]
            ]
            scores.append(sum(r.long_correct for r in group) / sum(r.long for r in group))
            print(f"{w:7} {p:9}", *(f"{v:.4f}" for v in scores))
            if p == "events":
                print(
                    f"  late: true register mass {mean(r.credit for r in group):.4f}, flips preference {mean(r.sensitive for r in group) / 96:.4f}"
                )
            else:
                d = [(by_key[i, w, "events"].reward - by_key[i, w, p].reward) / TRIALS for i in range(N)]
                print(
                    f"  reward events - {p}: {paired(d)}, {sum(x > 0 for x in d)} wins / {sum(x == 0 for x in d)} ties"
                )


def example(i):
    tape = Tape(i)
    print(f"Hidden evaluation key {tape.key}, switches {tape.cuts}")
    print(episode(i, tape, "mapped", "events", trace=True))


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
