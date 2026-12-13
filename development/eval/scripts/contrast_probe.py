"""Which new experience would distinguish equally fitting readings?

From development/: python -m eval.scripts.contrast_probe --example 0
Choose one sequence per pair, before observing any of the eight outcomes.
Only their anonymous trace vectors and a shared action enter selection.
Add --relevance for reward-free and reward-permuted query controls.
Use --fresh to compare opposing votes to broken sensor pairs on 256 new layouts.
"""

from dataclasses import dataclass, replace
from functools import partial
from itertools import product
from math import sqrt
from statistics import mean, stdev

import numpy as np
from eval.behavior import arguments, run
from eval.scripts.recall_probe import ORDERS, PAYLOADS, Sequence, move_to_front, preference, questions, read
from research.distinctions import Attempt, fit, same_partitions

ORIGINAL = range(64, 128)
FRESH = range(128, 384)
PAIRS = 8
WORLDS = tuple(product((0, 1), repeat=2))  # stable marker, one of two readings
RULES = ("witness", "random", "novel", "uncertain")
SHUFFLES = tuple(f"shuffle{k}" for k in range(4))


@dataclass(frozen=True)
class Case:
    x: tuple[int, ...]
    marker: int
    answers: tuple[int, int]  # scoring only: first named event, or first absence of the other

    def useful(self, stable):
        return self.marker == stable and self.answers[0] != self.answers[1]


def case(scene, row, order, gap, noise, neutral, position):
    trial = scene.trial(row, order, gap, noise)
    past, now = move_to_front(trial, 4 + neutral)
    if position:
        past[0], past[1] = past[1], past[0]
    x = tuple(read((past, now), "both").values())
    marker = row[-1] ^ scene.route
    first = row[2 * marker]
    absence = first if position and order[0] == marker else neutral
    return Case(x, marker, (first ^ scene.flip, absence ^ scene.flip))


def initial(scene):
    tape = []
    for row, trial, a, err in scene.training():
        named = read(trial, "both")
        first = row[2 * (row[6] ^ scene.route)]
        target = first ^ scene.flip
        tape.append(Attempt(tuple(named.values()), a, int(a == target) ^ err, ()))
    return tape, tuple(named)


def clock_parity(scene):
    """Split two nuisance time slots to keep all offered traces out of evaluation."""
    return scene.block // 8 % 2


def offers(scene):
    rng = np.random.default_rng([65103, scene.block])

    def sample():
        row = list(map(int, rng.integers(2, size=7)))
        row[5] = row[4] ^ clock_parity(scene)
        order = (0, 0, 1, 1) if rng.integers(2) else (1, 1, 0, 0)
        return case(scene, row, order, int(rng.integers(18, 30)), *map(int, rng.integers(2, size=3)))

    for _ in range(PAIRS):
        pair = sample(), sample()
        action, side, unstable = map(int, rng.integers(2, size=3))
        yield pair, action, side, unstable, int(rng.random() < 0.2)


def held_out(scene):
    # Disjoint from the offered orders and delays. Vary duration with
    # nuisance contents only, keeping each clock slot balanced.
    mixed = ORDERS + ((0, 1, 0, 1), (1, 0, 1, 0))
    for row, order, noise, neutral, pos in product(PAYLOADS, mixed, (0, 1), (0, 1), (0, 1)):
        if (row[4] ^ row[5]) == clock_parity(scene):
            continue
        gap = 34 + noise + 2 * row[1] + 4 * row[3]
        yield case(scene, row, order, gap, noise, neutral, pos)


def criteria(tree, history, x, action):
    """No requested role, hidden answer or future feedback enters here."""
    views = {preference(t, x) for t in same_partitions(tree, history, x)}
    p = tree.locate(x).current.probabilities(action)[1]
    distance = min(sum(a != b for a, b in zip(x, e.origin)) for e in history)
    return {"witness": int({"0", "1"} <= views), "random": 0, "novel": distance, "uncertain": p * (1 - p)}


def select(tree, history, options):
    selections = {p: "" for p in RULES}
    for left, right, action, tie in options:
        a, b = (criteria(tree, history, x, action) for x in (left, right))
        for p in RULES:
            side = tie if abs(a[p] - b[p]) <= 1e-10 else int(b[p] > a[p])
            selections[p] += str(side)
    return selections


def broken_pairs(history):
    """Learn exact bit identities and inversions from sensor columns alone."""
    # Orient columns so the first entry is zero. This also catches inversions.
    groups = {}
    pairs = []
    first = history[0].origin
    for j, bit in enumerate(first):
        pattern = bytes(e.origin[j] ^ bit for e in history)
        if not any(pattern):  # neither a repeated constant nor its complement can split the tape
            continue
        others = groups.setdefault(pattern, [])
        pairs.extend((j, k, bit ^ first[k]) for k in others)
        others.append(j)

    def surprise(x):
        return sum((x[j] ^ x[k]) != expected for j, k, expected in pairs)

    return surprise


def pair_surprises(history, options):
    surprise = broken_pairs(history)
    sites = ""
    for left, right, _, tie in options:
        a, b = surprise(left), surprise(right)
        sites += str(tie if a == b else int(b > a))
    return sites


def scramble(history, rng):
    """Break the reward-to-trace relation but keep both action-specific reward totals."""
    tape = history.copy()
    for a in (0, 1):
        ids = [i for i, e in enumerate(history) if e.action == a]
        for i, j in zip(ids, rng.permutation(ids)):
            tape[i] = replace(history[i], reward=history[j].reward)
    return tape


def controls(block, history, options):
    # Only the query selector is altered. The readout still receives the
    # original history and exactly the eight answers it actually requested.
    choices = {"pairs": pair_surprises(history, options)}
    for k, name in enumerate(SHUFFLES):
        tape = scramble(history, np.random.default_rng([82371, block, k]))
        tree = fit(tape, [e.reward for e in tape], 2, depth=2, dated=False)
        choices[name] = select(tree, tape, options)["witness"]
    return choices


def collect(offers, sites, stable, source):
    new = []
    useful = 0
    for side, (pair, a, _, coin, err) in zip(sites, offers, strict=True):
        trial = pair[int(side)]
        answer = trial.answers[source if trial.marker == stable else coin]
        new.append(Attempt(trial.x, a, int(a == answer) ^ err, ()))
        useful += trial.useful(stable)
    return new, useful


def evaluate(votes, probes, stable, source):
    """Uniform future test. Integrate both noise and the unknown reading of a volatile cue."""
    margin = wins = ties = 0
    for v, z in zip(votes, probes, strict=True):
        if z.marker != stable and z.answers[0] != z.answers[1]:
            continue  # fair payoff under either action
        right = v == str(z.answers[source])
        if v != ".":
            margin += 1 if right else -1
        if z.useful(stable):
            wins += right
            ties += v == "."
    return 0.5 + 0.3 * margin / len(probes), wins, ties


@dataclass(frozen=True)
class Record:
    block: int
    stable: int
    source: int
    policy: str
    locations: str
    actions: str
    rewards: str
    useful: int
    before: float
    after: float
    wins: int
    ties: int
    questions: str


def prepare(i, relevance=False, fresh=False):
    scene = Sequence((FRESH if fresh else ORIGINAL)[i])
    history, names = initial(scene)
    tree = fit(history, [e.reward for e in history], 2, depth=2, dated=False)
    menu = list(offers(scene))
    options = [(a.x, b.x, move, tie) for (a, b), move, tie, _, _ in menu]
    choices = select(tree, history, options)
    if fresh:
        choices = {
            "witness": choices["witness"],
            "pairs": pair_surprises(history, options),
            "random": choices["random"],
        }
    elif relevance:
        choices.update(controls(scene.block, history, options))
    return scene, history, names, tree, menu, choices


def block(i, relevance=False, fresh=False):
    scene, history, names, initial_tree, menu, choices = prepare(i, relevance, fresh)
    probes = list(held_out(scene))
    occupied = {e.origin for e in history} | {z.x for pair, *_ in menu for z in pair}
    if any(z.x in occupied for z in probes):
        raise AssertionError("A test trace was previously offered or visited")

    def votes(tree):
        return "".join(preference(tree, z.x) for z in probes)

    old = votes(initial_tree)
    results = []
    fitted = {}
    for stable, source in WORLDS:
        before = evaluate(old, probes, stable, source)[0]
        for rule, sites in choices.items():
            more, useful = collect(menu, sites, stable, source)
            key = tuple(more)
            if key not in fitted:
                tape = history + more
                tree = fit(tape, [e.reward for e in tape], 2, depth=2, dated=False)
                fitted[key] = votes(tree), questions(tree, names)
            final, structure = fitted[key]
            after, wins, ties = evaluate(final, probes, stable, source)
            moves = "".join(str(e.action) for e in more)
            rewards = "".join(str(e.reward) for e in more)
            results.append(
                Record(
                    scene.block,
                    stable,
                    source,
                    rule,
                    sites,
                    moves,
                    rewards,
                    useful,
                    before,
                    after,
                    wins,
                    ties,
                    structure,
                )
            )
    return results


def display(rows, relevance=False, fresh=False):
    layouts = FRESH if fresh else ORIGINAL
    compared = ("witness", "pairs", "random") if fresh else RULES
    policies = compared + (("pairs", *SHUFFLES) if relevance else ())
    table = {(r.block, r.stable, r.source, r.policy): r for r in rows}
    keys = set(product(layouts, (0, 1), (0, 1), policies))
    if len(rows) != len(keys) or set(table) != keys:
        raise ValueError("Missing or duplicate contrast record")
    for i in layouts:
        group = [r for r in rows if r.block == i]
        if len({r.actions for r in group}) != 1 or any(
            len({r.locations for r in group if r.policy == p}) != 1 for p in policies
        ):
            raise ValueError("Changing hidden payoffs changed a query or action")
    print(f"Expected test payoff before {mean(r.before for r in rows):.5f}. Matched layouts: {len(layouts)}.")
    print("policy       useful/8    disputed   test EV    witness minus policy (paired SE)    W/T/L")
    groups = {p: (p,) for p in compared}
    if relevance:
        groups.update(pairs=("pairs",), shuffled=SHUFFLES)
    for name, members in groups.items():
        group = [r for r in rows if r.policy in members]
        # Average over all shuffles *within* a layout. Four draws do not
        # supply four times as many independent layouts.
        delta = [
            mean(
                table[i, s, c, "witness"].after - table[i, s, c, p].after for s, c in WORLDS for p in members
            )
            for i in layouts
        ]
        disputed = mean((r.wins + r.ties / 2) / 384 for r in group)
        wins = sum(d > 1e-10 for d in delta)
        losses = sum(d < -1e-10 for d in delta)
        print(
            f"{name:<10}    {mean(r.useful for r in group):.3f}       {disputed:.4f}    "
            f"{mean(r.after for r in group):.5f}     {mean(delta):+.5f} ({stdev(delta) / sqrt(len(layouts)):.5f})"
            f"          {wins}/{len(delta) - wins - losses}/{losses}"
        )


def example(i, relevance=False, fresh=False):
    scene, tape, names, tree, menu, choices = prepare(i, relevance, fresh)
    print(f"Layout {scene.block}, before feedback: {questions(tree, names)}")
    count = broken_pairs(tape) if "pairs" in choices else None
    for k, (pair, move, tie, _, _) in enumerate(menu):
        readings = ["".join(preference(t, z.x) for t in same_partitions(tree, tape, z.x)) for z in pair]
        detail = f" Broken pairs: {[count(z.x) for z in pair]}. Tie side: {tie}." if count else ""
        print(f" Menu {k}: try action {move}, votes at left and right: {readings}.{detail}")
    for name, sites in choices.items():
        print(f"{name:<10} choose {sites} (0 left, 1 right)")


if __name__ == "__main__":
    parser = arguments(__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--relevance", action="store_true", help="add controls for learned relevance")
    mode.add_argument("--fresh", action="store_true", help="compare against broken pairs on new layouts")
    args = parser.parse_args()
    settings = {"relevance": args.relevance, "fresh": args.fresh}
    worker = partial(block, **settings)
    report = partial(display, **settings)
    preview = partial(example, **settings)
    run(parser, args, len(FRESH if args.fresh else ORIGINAL), worker, report, preview)
