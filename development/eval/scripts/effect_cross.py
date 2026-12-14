"""One prefix where choice and time are indistinguishable, then cross them.

From development/: python -m eval.scripts.effect_cross --example 0
"""

from dataclasses import dataclass
from itertools import product
from random import Random
from statistics import mean
from types import SimpleNamespace

from eval.scripts.quiet_probe import paired
from eval.scripts.revision_probe import main
from research.effects import Effects, bucket, key

N, START = 64, 2710000
KINDS = ("use", "gap", "replay", "warm", "both")
PHASES = ("linked", "crossed")
GAPS = (3, 7)
LENGTH = 96


def rich(kind, used, long, donor):
    if kind == "use":
        return not used
    if kind == "gap":
        return long
    if kind == "replay":
        return not donor
    if kind == "warm":
        return used
    if kind == "both":
        return used != long
    raise ValueError(kind)


@dataclass(frozen=True)
class Schedule:
    target: int
    choices: tuple[int, ...]
    gaps: tuple[int, ...]
    donor: tuple[int, ...]
    coins: tuple[float, ...]

    def stream(self, kind):
        # The initial visit has no local predecessor. Its outcome is
        # identical between worlds. Intervening visits do not change
        # the chosen rate except through the elapsed gap.
        yield 0, self.choices[0], int(self.coins[0] < 0.5)
        for t, gap in enumerate(self.gaps, 1):
            used = self.choices[t - 1] == self.target
            donor = self.donor[t - 1] == self.target
            high = rich(kind, used, gap == GAPS[1], donor)
            a = self.choices[t]
            p = (0.9 if high else 0.3) if a == self.target else 0.5
            yield gap, a, int(self.coins[t] < p)


def schedule(i, start=START):
    rng = Random(start + i)
    target = rng.randrange(2)
    n = 2 * LENGTH + 1
    choices = tuple(rng.randrange(2) for _ in range(n))
    donor = tuple(rng.randrange(2) for _ in range(n))
    gaps = tuple(GAPS[u != target] if t < LENGTH else rng.choice(GAPS) for t, u in enumerate(choices[:-1]))
    return Schedule(target, choices, gaps, donor, tuple(rng.random() for _ in range(n)))


@dataclass
class Result:
    tape: int
    kind: str
    phase: str
    uses: float
    pauses: float
    choice: float
    clock: float
    interaction: float
    error: float
    constant: float
    last: float
    time: float
    joint: float


def measure(i, kind, phase, a, m):
    law = m.actions[a]
    # Rows: previous target vs alternative. Columns: short vs long.
    cells = tuple(product((a, 1 - a), GAPS))
    truth = [
        0.6 if kind == "replay" else 0.9 if rich(kind, u == a, g == GAPS[1], False) else 0.3 for u, g in cells
    ]

    def error(probs):
        return mean((p - q) ** 2 for p, q in zip(probs, truth))

    def fixed(form, u, g):
        cell = law.cells.get(key(form, u, bucket(g)))
        return 0.5 if cell is None else cell.mean()

    fitted = [m.means(u, g)[a] for u, g in cells]
    p, q, r, s = fitted
    w = law.weights
    return Result(
        i,
        kind,
        phase,
        w[1] + w[3],
        w[2] + w[3],
        (r + s - p - q) / 2,
        (q + s - p - r) / 2,
        (s - q) - (r - p),
        error(fitted),
        *(error([fixed(form, u, g) for u, g in cells]) for form in range(4)),
    )


def block(i, start=START):
    tape = schedule(i, start)
    rows = []
    for kind in KINDS:
        time = SimpleNamespace(events=0)
        m = Effects(time)
        for t, (gap, u, y) in enumerate(tape.stream(kind)):
            time.events += gap
            m.observe(u, y)
            if t in (LENGTH, 2 * LENGTH):
                rows.append(measure(i, kind, PHASES[t // LENGTH - 1], tape.target, m))
    return rows


def display(rows):
    by_key = {(r.tape, r.kind, r.phase): r for r in rows}
    keys = set(product(range(N), KINDS, PHASES))
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Missing or repeated histories")
    for i in range(N):
        a, b = (by_key[i, k, "linked"] for k in ("use", "gap"))
        if any(getattr(a, f) != getattr(b, f) for f in ("uses", "pauses", "choice", "clock", "interaction")):
            raise ValueError("Identical experience produced different predictions")
    print(
        "Source. Choice/gap weights. Choice, gap, interaction contrasts. Probability MSE: mixture, constant, last, gap, both."
    )
    for phase in PHASES:
        print(phase)
        for kind in KINDS:
            group = [by_key[i, kind, phase] for i in range(N)]
            print(
                f"{kind:8}",
                *(f"{mean(getattr(r, f) for r in group):.4f}" for f in list(Result.__annotations__)[3:]),
            )
        values = [by_key[i, "use", phase].choice - by_key[i, "gap", phase].choice for i in range(N)]
        print("Choice contrast, use minus gap:", paired(values), sum(v > 0 for v in values), "positive")
    print("Equal-weight MSE, crossed minus fixed forms (paired by whole schedule).")
    for f in ("constant", "last", "time", "joint"):
        delta = [
            mean(r.error - getattr(r, f) for r in (by_key[i, k, "crossed"] for k in KINDS)) for i in range(N)
        ]
        print(f, paired(delta))


def example(i):
    for row in block(i):
        print(row)


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
