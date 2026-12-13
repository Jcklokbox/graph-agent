"""Cross the search-depth diagnosis with a fresh, jointly encoded relay test.

The literal scenes repeat the earlier test. Both masked sizes are new.
Run from development/: python -m eval.scripts.crossed_probe --example 0
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np
from eval.behavior import arguments, run
from eval.scripts.relay_probe import BLOCKS, CHANGES, FORKS, N, Scene, independent, votes
from research.distinctions import Attempt, fit
from research.routes import learn_map

CASES = ("literal", "masked128", "masked256")
POLICIES = ("capped", "capped-seen", "full", "full-seen", "undated-seen", "independent")


class Masked:
    """Hide the useful marker and taste in relations with a fresh anonymous bit."""

    def __init__(self, source):
        self.source = source
        rng = np.random.default_rng([22117, source.block])
        self.order = tuple(map(int, rng.permutation(8)))
        self.mask = tuple(map(int, rng.integers(2, size=8)))
        n = len(source.trips)
        self.keys = list(map(int, rng.integers(2, size=6 * n))) + [0]
        # Balance each pair of successive masks conditionally, not just overall.
        pairs = defaultdict(list)
        for t, (room, cue, action, _) in enumerate(source.trips):
            pairs[room, cue, action].append(3 * t + 1)
        for t, (room, marker, _, _) in enumerate(source.relays):
            pairs[room, marker].append(3 * n + 2 * t)
        for indices in pairs.values():
            for i, t in enumerate(rng.permutation(indices)):
                self.keys[t : t + 2] = [i % 2, (i // 2) % 2]
        for food in (0, 1):
            trials = [5 * n + t for t, row in enumerate(source.tastes) if row[0] == food]
            for i, t in enumerate(rng.permutation(trials)):
                self.keys[t] = i % 2

    def encode(self, bits, key):
        *other, marker, taste = self.source.decode(bits)
        encoded = [0] * 8
        for j, b, flip in zip(self.order, (*other, marker ^ key, taste ^ key, key), self.mask):
            encoded[j] = b ^ flip
        return tuple(encoded)

    def inputs(self, changed, bad):
        old = self.source.tape(changed, bad)
        states = [self.encode(e.origin, self.keys[i]) for i, e in enumerate(old)]
        probes = [self.encode(self.source.observe(0, *row), k) for row in FORKS for k in (0, 1)]
        arrivals = states[1:] + [probes[0]]
        tape = [Attempt(x, e.action, e.reward, y) for x, e, y in zip(states, old, arrivals)]
        answers = "".join(a * 2 for a in self.source.required(changed, bad))
        return tape, probes, answers


def scenes(case, block):
    if case == "literal":
        old = Scene(block)
        probes = [old.observe(0, *row) for row in FORKS]
        return lambda c, b: (old.tape(c, b), probes, old.required(c, b))
    size, offset = {"masked128": (N, BLOCKS), "masked256": (2 * N, 2 * BLOCKS)}[case]
    return Masked(Scene(block + offset, samples=size)).inputs


def predictions(tape, probes):
    width = len(tape[0].origin)
    for depth, dated, name in ((3, True, "capped"), (width, True, "full"), (width, False, "undated")):
        rewards = fit(tape, [e.reward for e in tape], 2, depth=depth, dated=dated)
        for seen in (False, True) if dated else (True,):
            graph = learn_map(tape, rewards, horizon=3, depth=depth, dated=dated, observed_only=seen)
            policy = name + ("-seen" if seen else "")
            yield policy, votes(graph, probes), len(graph.outcomes)
        if name == "full":
            yield "independent", independent(tape, rewards, probes, depth=width), None


@dataclass(frozen=True)
class Record:
    block: int
    case: str
    changed: str
    bad: int
    policy: str
    votes: str
    targets: str
    groups: int | None


def block(i):
    records = []
    for case in CASES:
        inputs = scenes(case, i)
        for changed, bad in product(CHANGES, (0, 1)):
            tape, probes, required = inputs(changed, bad)
            for name, answers, groups in predictions(tape, probes):
                records.append(Record(i, case, str(changed), bad, name, answers, required, groups))
    return records


def display(records):
    series = {(r.case, r.policy, r.block, r.changed, r.bad): r for r in records}
    expected = set(product(CASES, POLICIES, range(BLOCKS), map(str, CHANGES), (0, 1)))
    if len(records) != len(expected) or set(series) != expected:
        raise ValueError("Incomplete, unexpected or duplicate record")
    print(
        f"Every first choice across three link configurations and opposite devaluations. Blocks / {BLOCKS}."
    )
    for policy in POLICIES:
        counts = []
        for case in CASES:
            by_block = [
                [series[case, policy, i, str(c), b] for c, b in product(CHANGES, (0, 1))]
                for i in range(BLOCKS)
            ]
            passed = sum(all(row.votes == row.targets for row in rows) for rows in by_block)
            counts.append(f"{case}: {passed:2d}")
        print(f"{policy:15} " + "   ".join(counts))


def example(i):
    for case in CASES:
        tape, probes, target = scenes(case, i)(0, 0)
        print(f"{case}: relink room 0, devalue food 0; target {target}")
        for policy, answers, groups in predictions(tape, probes):
            print(f"  {policy:15} {answers}  groups: {groups or '-'}")


if __name__ == "__main__":
    parser = arguments(__doc__)
    run(parser, parser.parse_args(), BLOCKS, block, display, example)
