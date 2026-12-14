"""Short public falsifier for contextual interference. Never a qualification run."""

from functools import partial
from random import Random
from statistics import mean

from revisit.notebooks import Focused, Means, Pick
from revisit.pilot import seed

SCENES = ("plain", "lights", "signal", "xor", "recall")


def menu(scene, i, n=192):
    if scene not in SCENES:
        raise ValueError(scene)

    def rng(label):
        return Random(seed(f"interference-dev|{scene}|{i}|{label}"))

    layout = rng("layout")
    key = layout.randrange(2)
    order = layout.sample(range(3), 3)
    mask = layout.choices((0, 1), k=3)

    def show(*values):
        return tuple(v ^ values[j] for v, j in zip(mask, order))

    price = rng("price")
    p = price.uniform(0.48, 0.78)
    q = price.uniform(0.1, p - 0.1)
    r = price.uniform(p + 0.08, 0.985)
    cut = rng("turn").randint(n // 4, 2 * n // 3)
    target = layout.randrange(2) if scene not in ("plain", "lights") else 0
    cues, coins = rng("cues"), rng("coins")
    rows = []
    for t in range(n):
        a, b, c = cues.choices((0, 1), k=3)
        bit, frame = 0, show(a, b, c)
        if scene == "plain":
            frame = show(0, 0, 0)
        if scene == "signal":
            bit = a
        if scene == "xor":
            bit = a ^ b
        if scene == "recall":
            bit = a
            rows.append((show(0, 0, bit), 0, 0.5, 0.5, 0.5, coins.random()))
            if cues.randrange(2):
                rows.append((show(0, 1, 0), 0, 0.5, 0.5, 0.5, coins.random()))
            frame = show(1, 0, 0)
        changed = t >= cut and bit == target
        rows.append((frame, key ^ bit, p, q, r if changed else q, coins.random()))
    return seed(f"interference-dev|{scene}|{i}|agent") & 0xFFFFFFFF, rows


def earn(make, data, change):
    identity, rows = data
    actor = make(identity)
    score, rate, hits, total = 0, 0, 0, 0
    x = (*rows[0][0], 0.5)
    for t, (frame, a, p, q, r, u) in enumerate(rows):
        choice = actor.step(x)
        assert choice in (0, 1)
        if q != r:
            hits += choice != a
            total += 1
        value = p if choice == a else r if change else q
        reward = int(u < value)
        score += reward
        rate += value
        x = (*(rows[t + 1][0] if t + 1 < len(rows) else frame), reward)
        actor.learn(x)
    return score / len(rows), rate / len(rows), hits / total


def explore(actors, count=48, scenes=SCENES, start=0):
    tapes = [[menu(s, i) for i in range(start, start + count)] for s in scenes]
    print("actor       both  stable change rates  stay%  use%       " + " ".join(s.center(6) for s in scenes))
    for name, make in actors.items():
        results = [[[earn(make, tape, side) for side in (False, True)] for tape in group] for group in tapes]
        slots = [mean(side[0] for pair in group for side in pair) for group in results]
        stable, change = (
            [mean(c) for c in zip(*side)] for side in zip(*(pair for g in results for pair in g))
        )
        cells = (mean(slots), stable[0], change[0], (stable[1] + change[1]) / 2, 1 - stable[2], change[2])
        print(
            f"{name:<10}",
            *(f"{100 * v:6.2f}" for v in cells),
            "  ",
            *(f"{100 * v:6.2f}" for v in slots),
            flush=True,
        )


if __name__ == "__main__":
    explore(
        {
            "bonus": partial(Means, decay=0.95, bonus=0.04),
            "focused": Focused,
            "pick2": partial(Pick, bits=False),
            "pick5": Pick,
        }
    )
