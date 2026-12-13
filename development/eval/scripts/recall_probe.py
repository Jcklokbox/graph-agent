"""When the question comes *after* a delay, which supplied trace should be read?

From development/: python -m eval.scripts.recall_probe --example 0
Every trial is a separate sequence with one explicitly offered decision at the end.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from eval.behavior import arguments, run, vote
from research.distinctions import Attempt, Question, fit, same_partitions
from research.traces import Traces

BLOCKS = 32
SIZES = (128, 256)
WORLDS = ("events", "clock")
BANKS = ("now", "window", "events", "both")
PAYLOADS = tuple(product((0, 1), repeat=7))  # A1,A2,B1,B2,time1,time2,question
ORDERS = ((0, 1, 1, 0), (1, 0, 0, 1))


class Sequence:
    def __init__(self, block):
        self.block = block
        self.flip, self.route, self.late = block % 2, block // 2 % 2, block // 4 % 2
        rng = np.random.default_rng([71019, block])
        self.order = tuple(map(int, rng.permutation(4)))
        self.mask = tuple(map(int, rng.integers(2, size=4)))

    def frame(self, a, b, payload, question):
        bits = [0] * 4
        for j, v, flip in zip(self.order, (a, b, payload, question), self.mask):
            bits[j] = int(v) ^ flip
        return tuple(bits)

    def trial(self, row, order, gap, noise):
        # Both event types occur twice, with arbitrary interleaving.
        observed = []
        visits = [0, 0]
        for marker in order:
            value = row[2 * marker + visits[marker]]
            observed.append(self.frame(marker == 0, marker == 1, value, noise))
            visits[marker] += 1
        for i in range(gap):
            observed.append(self.frame(0, 0, i % 2, noise))

        # Fixed guard frames cover every single-bit condition that a clock
        # slot can satisfy. Changing a time slot cannot change an event end.
        guards = [self.frame(0, 0, b, b) for b in (0, 1)]
        clock = [self.frame(0, 0, b, noise) for b in row[4:6]]
        observed.extend(guards + clock + guards)
        return observed, self.frame(0, 0, noise, row[6])

    def correct(self, row, world):
        marker = row[6] ^ self.route
        index = 2 * marker + (marker ^ self.late) if world == "events" else 4 + marker
        return row[index] ^ self.flip

    def requested(self, world, branch):
        """Ground truth for auditing a learned question, never used in training."""
        marker = branch ^ self.mask[3] ^ self.route
        if world == "clock":
            return f"lag{4 - marker}:x{self.order[2]}"
        age = "last" if marker ^ self.late else "first"
        return f"{age}(x{self.order[marker]}={1 ^ self.mask[marker]}):x{self.order[2]}"

    def training(self):
        rng = np.random.default_rng([12869, self.block])
        coins = rng.integers(2, size=len(PAYLOADS))
        for repeat in (0, 1):
            for i in rng.permutation(len(PAYLOADS)):
                row = PAYLOADS[i]
                trial = self.trial(
                    row, rng.permutation((0, 0, 1, 1)), int(rng.integers(5)), int(rng.integers(2))
                )
                yield row, trial, int(coins[i]) ^ repeat, int(rng.random() < 0.2)


def read(trial, bank):
    past, now = trial
    traces = Traces(4, 14)
    for frame in past:
        traces.see(frame)
    return traces.read(now, window=bank in ("window", "both"), events=bank in ("events", "both"))


def preference(tree, x):
    table = tree.locate(x).current
    return vote([table.probabilities(a)[1] for a in (0, 1)])


def questions(tree, names):
    if not isinstance(tree, Question):
        return preference(tree, ())
    left, right = (questions(child, names) for child in tree.children)
    return f"{names[tree.sensor]}[0:{left},1:{right}]"


def identified(tree, names, scene, world):
    return (
        isinstance(tree, Question)
        and names[tree.sensor] == f"x{scene.order[3]}"
        and all(
            isinstance(child, Question) and names[child.sensor] == scene.requested(world, b)
            for b, child in enumerate(tree.children)
        )
    )


@dataclass(frozen=True)
class Record:
    block: int
    samples: int
    bank: str
    world: str
    short: str
    long: str
    required: str
    identified: int
    questions: str


def attempts(scene, world, inputs, train):
    return [
        Attempt(tuple(x.values()), a, int(a == scene.correct(row, world)) ^ err, ())
        for x, (row, _, a, err) in zip(inputs, train, strict=True)
    ]


def block(i):
    scene = Sequence(i)
    train = list(scene.training())
    tests = [(z, order, row) for z, order in enumerate(ORDERS) for row in PAYLOADS]
    records = []
    for bank in BANKS:
        inputs = [read(trial, bank) for _, trial, _, _ in train]
        names = tuple(inputs[0])
        probes = [
            [tuple(read(scene.trial(row, order, gap, z), bank).values()) for z, order, row in tests]
            for gap in (2, 40)
        ]
        for world in WORLDS:
            required = "".join(str(scene.correct(row, world)) for _, _, row in tests)
            tape = attempts(scene, world, inputs, train)
            for n in SIZES:
                tree = fit(tape[:n], [e.reward for e in tape[:n]], 2, depth=2, dated=False)
                answers = ["".join(preference(tree, x) for x in group) for group in probes]
                records.append(
                    Record(
                        i,
                        n,
                        bank,
                        world,
                        *answers,
                        required,
                        int(identified(tree, names, scene, world)),
                        questions(tree, names),
                    )
                )
    return records


def display(rows):
    index = {(r.samples, r.bank, r.world, r.block): r for r in rows}
    keys = set(product(SIZES, BANKS, WORLDS, range(BLOCKS)))
    if set(index) != keys or len(rows) != len(keys):
        raise ValueError("Missing or duplicate recall record")
    print(f"Strict on every probe in a block. Counts out of {BLOCKS}.")
    print("trials  bank     events   clock  both-long  both-identified  both-short")
    for n, bank in product(SIZES, BANKS):
        pairs = [[index[n, bank, w, i] for w in WORLDS] for i in range(BLOCKS)]
        events, clock = [sum(pair[j].long == pair[j].required for pair in pairs) for j in (0, 1)]
        both = [pair for pair in pairs if all(r.long == r.required for r in pair)]
        matched = sum(all(r.identified for r in pair) for pair in both)
        short = sum(all(r.short == r.required for r in pair) for pair in pairs)
        print(
            f"{n:4}    {bank:<7}    {events:3}     {clock:3}       {len(both):3}         {matched:3}             {short:3}"
        )


def example(i):
    scene = Sequence(i)
    print("Anonymous sensor indices for A, B, content and final question:", scene.order, "flips", scene.mask)
    for r in block(i):
        if r.bank == "both":
            print(
                f"{r.samples} {r.world}: {r.questions}   all long-delay preferences correct: {r.long == r.required}"
            )


def move_to_front(trial, index):
    """Move one existing neutral frame. Keep the sequence length and all frames."""
    past, now = trial
    if not 4 <= index < len(past) - 6:
        raise ValueError("Choose a neutral frame between the events and the guards")
    return [past[index], *past[:index], *past[index + 1 :]], now


def shifted_training(scene, count):
    """Pick trials and frames without looking at their question, answer or reward."""
    train = list(scene.training())
    rng = np.random.default_rng([61007, scene.block])
    eligible = [t for t, (_, (past, _), _, _) in enumerate(train) if len(past) > 10]
    for t in rng.choice(eligible, count, replace=False):
        row, trial, action, error = train[t]
        slot = int(rng.integers(4, len(trial[0]) - 6))
        train[t] = row, move_to_front(trial, slot), action, error
    return train


@dataclass(frozen=True)
class Prefix:
    block: int
    moved: int
    world: str
    plain: str
    front0: str
    front1: str
    required: str
    witnesses: str  # plain, front0, front1, in that order
    identified: int
    questions: str


ARMS = ((0, 0), (BLOCKS, 0), (BLOCKS, 32))  # layout offset, number of changed training sequences


def prefix_block(i):
    records = []
    for offset, count in ARMS:
        scene = Sequence(offset + i)
        train = shifted_training(scene, count)
        inputs = [read(trial, "both") for _, trial, _, _ in train]
        names = tuple(inputs[0])
        tests = [(row, scene.trial(row, order, 40, z)) for z, order in enumerate(ORDERS) for row in PAYLOADS]
        patterns = []
        for slot in (None, 4, 5):
            trials = [trial if slot is None else move_to_front(trial, slot) for _, trial in tests]
            patterns.append([tuple(read(trial, "both").values()) for trial in trials])

        for world in WORLDS:
            required = "".join(str(scene.correct(row, world)) for row, _ in tests)
            tape = attempts(scene, world, inputs, train)
            tree = fit(tape, [e.reward for e in tape], 2, depth=2, dated=False)
            answers = []
            flags = []
            for group in patterns:
                votes = []
                for x in group:
                    alternatives = [preference(t, x) for t in same_partitions(tree, tape, x)]
                    votes.append(alternatives[0])
                    flags.append("!" if {"0", "1"} <= set(alternatives) else "-")
                answers.append("".join(votes))
            records.append(
                Prefix(
                    scene.block,
                    count,
                    world,
                    *answers,
                    required,
                    "".join(flags),
                    int(identified(tree, names, scene, world)),
                    questions(tree, names),
                )
            )
    return records


def prefix_display(rows):
    by_key = {(r.block, r.moved, r.world): r for r in rows}
    keys = {(start + i, n, w) for start, n in ARMS for i in range(BLOCKS) for w in WORLDS}
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Missing or duplicate prefix record")
    print(f"Both tasks. Blocks out of {BLOCKS}. Witness: any strict conflict with an equally fitting tree.")
    print("first block  moved   plain   all variants   all+identified   witness")
    for start, n in ARMS:
        pairs = [[by_key[start + i, n, w] for w in WORLDS] for i in range(BLOCKS)]
        plain = sum(all(r.plain == r.required for r in pair) for pair in pairs)
        passed = [pair for pair in pairs if all(r.plain == r.front0 == r.front1 == r.required for r in pair)]
        matched = sum(all(r.identified for r in pair) for pair in passed)
        disputed = sum(any("!" in r.witnesses for r in pair) for pair in pairs)
        print(
            f"{start:6}        {n:3}     {plain:3}       {len(passed):3}            {matched:3}           {disputed:3}"
        )


def prefix_example(i):
    """Show the actual competing readings of one delayed question."""
    scene = Sequence(i)
    train = list(scene.training())
    inputs = [read(trial, "both") for _, trial, _, _ in train]
    names = tuple(inputs[0])
    tape = attempts(scene, "events", inputs, train)
    tree = fit(tape, [e.reward for e in tape], 2, depth=2, dated=False)

    # Ask for the earlier of the two event traces, with content 1. Move
    # a neutral frame with content 0 in front. The right answer is unchanged.
    row = (1, 0, 1, 0, 0, 1, scene.late ^ scene.route)
    trial = scene.trial(row, ORDERS[0], 40, 0)
    original = tuple(read(trial, "both").values())
    shifted = tuple(read(move_to_front(trial, 4), "both").values())
    for k, label in enumerate(("A", "B")):
        print(f"{label} marked by x{scene.order[k]}={1 ^ scene.mask[k]}")
    print("A:1, B:1, B:0, A:0, then neutral frames. Final question: first", "AB"[scene.late])
    print(
        f"Required action: {scene.correct(row, 'events')}. Original preference: {preference(tree, original)}."
    )
    print("Move a neutral 0 to the start. Same 50 frames. First line: fitted tree.")
    for candidate in same_partitions(tree, tape, shifted):
        if any(tree.locate(e.origin) is not candidate.locate(e.origin) for e in tape):
            raise AssertionError("A training row changed leaves")
        path = []
        node = candidate
        while isinstance(node, Question):
            b = shifted[node.sensor]
            path.append(f"{names[node.sensor]}={b}")
            node = node.children[b]
        p, q = (node.current.probabilities(a)[1] for a in (0, 1))
        print(f"  {candidate.bits:.3f} bits, same {len(tape)} rows: " + " -> ".join(path))
        print(f"    reward estimates {p:.3f}, {q:.3f}; prefer {preference(candidate, shifted)}")


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--prefix", action="store_true", help="move a neutral frame before both events")
    args = parser.parse_args()
    if args.prefix:
        run(parser, args, BLOCKS, prefix_block, prefix_display, prefix_example)
    else:
        run(parser, args, BLOCKS, block, display, example)
