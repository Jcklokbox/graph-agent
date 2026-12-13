"""What if an intermediate connection changes before either food has a different value?

Compare fixed readouts on common, balanced experience, not a free-learning score.
From development/: python -m eval.scripts.relay_probe --example 0
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from eval.behavior import arguments, run, vote
from research.distinctions import Attempt, fit
from research.routes import immediate, learn_map

BLOCKS, N = 32, 128
CHANGES = (None, 0, 1)
FORKS = tuple(product((0, 1), repeat=4))  # room, cue, two irrelevant bits
POLICIES = ("two-step", "undated", "recent", "independent", "three-step", "given-cache", "given-links")


class Scene:
    """Three stages. The food values change only after all route experience is over."""

    def __init__(self, block, samples=N):
        self.block = block
        self.entry = (block & 1, (block >> 1) & 1)
        self.exit = ((block >> 2) & 1, (block >> 3) & 1)
        rng = np.random.default_rng([15899, block])
        self.order = tuple(map(int, rng.permutation(7)))
        self.mask = tuple(map(int, rng.integers(2, size=7)))
        # Every fork (room, cue, action) and relay (room, marker) gets equal coverage.
        self.trips = tuple(FORKS[i] for _ in range(samples // 16) for i in rng.permutation(16))
        self.relays = tuple(FORKS[i] for _ in range(samples // 16) for i in rng.permutation(16))
        self.tastes = tuple(FORKS[i] for _ in range(samples // 16) for i in rng.permutation(16))
        self.random = [tuple(map(int, row)) for row in rng.integers(2, size=(samples, 14))]
        self.draws = rng.random((3, samples))
        self.draws[-1, -1] = 0.95

    def observe(self, stage, room, cue, marker, food):
        logical = (stage == 0, stage == 1, stage == 2, room, cue, marker, food)
        bits = [0] * 7
        for j, b, flip in zip(self.order, logical, self.mask):
            bits[j] = int(b) ^ flip
        return tuple(bits)

    def decode(self, bits):
        """For the privileged controls and experimental checks only."""
        return tuple(bits[j] ^ f for j, f in zip(self.order, self.mask))

    def tape(self, changed, bad):
        rows = []
        for i, (room, cue, action, distractor) in enumerate(self.trips):
            b = self.random[i]
            marker = action ^ cue ^ self.entry[room]
            food = marker ^ self.exit[room]
            rows.append((self.observe(0, room, cue, distractor, b[0]), action, 0))
            rows.append((self.observe(1, room, b[1], marker, b[2]), b[3], 0))
            rows.append((self.observe(2, b[4], b[5], b[6], food), b[7], int(self.draws[0, i] < 0.9)))

        # No more forks. Only one room changes. Outcomes are still equally good.
        for i, (room, marker, cue, distractor) in enumerate(self.relays):
            b = self.random[i]
            food = marker ^ self.exit[room] ^ int(room == changed)
            rows.append((self.observe(1, room, cue, marker, distractor), b[8], 0))
            rows.append((self.observe(2, b[9], b[10], b[11], food), b[12], int(self.draws[1, i] < 0.9)))

        # No more relays either. Only here is either food devalued.
        for i, (food, room, cue, marker) in enumerate(self.tastes):
            reward = int(self.draws[2, i] < (0.1 if food == bad else 0.9))
            rows.append((self.observe(2, room, cue, marker, food), self.random[i][13], reward))
        arrivals = [s for s, _, _ in rows[1:]] + [self.observe(0, *FORKS[0])]
        return [Attempt(x, a, r, y) for (x, a, r), y in zip(rows, arrivals)]

    def required(self, changed, bad):
        return "".join(
            str((1 - bad) ^ self.entry[room] ^ self.exit[room] ^ cue ^ int(room == changed))
            for room, cue, _, _ in FORKS
        )


def votes(graph, probes):
    return "".join(vote(graph.at(x).scores) for x in probes)


def graph_for(tape, dated=True):
    rewards = fit(tape, [e.reward for e in tape], 2, depth=3, dated=dated)
    return learn_map(tape, rewards, depth=3, dated=dated, horizon=3)


def independent(tape, rewards, probes, depth=3):
    """Same three-decision lookahead after predicting each raw next bit separately."""
    width = len(tape[0].origin)
    states = tuple(product((0, 1), repeat=width))
    now = np.array([immediate(rewards.locate(x).current) for x in states])
    transition = np.ones((len(states), 2, len(states)))
    for j in range(width):
        model = fit(tape, [e.destination[j] for e in tape], 2, depth=depth)
        p = np.array([immediate(model.locate(x).current) for x in states])
        transition *= np.where(np.array(states)[:, j], p[:, :, None], 1 - p[:, :, None])
    if not np.allclose(transition.sum(axis=2), 1.0):
        raise AssertionError("Invalid next-state distribution")
    scores = now
    for _ in range(2):
        scores = now + transition @ scores.max(axis=1)
    return "".join(vote(scores[states.index(x)]) for x in probes)


def privileged(scene, tape):
    """Role labels supplied; compare stored final outcomes with updated intermediate links."""
    entry, old, edge = {}, {}, {}
    meals = [[0, 0], [0, 0]]
    for i, event in enumerate(tape):
        f, w, h, room, cue, marker, food = scene.decode(event.origin)
        if f:
            key = room, cue, event.action
            entry[key] = scene.decode(event.destination)[5]
            old[key] = scene.decode(tape[i + 1].destination)[6]
        if w:
            edge[room, marker] = scene.decode(event.destination)[6]
        if h:
            meals[food][event.reward] += 1
    value = [(s + 0.5) / (s + f + 1) for f, s in meals]
    cache, update = "", ""
    for room, cue, _, _ in FORKS:
        cache += vote([value[old[room, cue, a]] for a in (0, 1)])
        update += vote([value[edge[room, entry[room, cue, a]]] for a in (0, 1)])
    return cache, update


@dataclass(frozen=True)
class Record:
    block: int
    changed: str
    bad: int
    policy: str
    votes: str
    targets: str

    @property
    def passed(self):
        return self.votes == self.targets


def block(i):
    scene = Scene(i)
    probes = [scene.observe(0, *row) for row in FORKS]
    records = []
    for changed, bad in product(CHANGES, (0, 1)):
        tape = scene.tape(changed, bad)
        graph = graph_for(tape)
        cached, linked = privileged(scene, tape)
        choices = {
            "two-step": votes(graph.shorter, probes),
            "undated": votes(graph_for(tape, dated=False), probes),
            "recent": votes(graph_for(tape[-2 * N :]), probes),
            "independent": independent(tape, graph.rewards, probes),
            "three-step": votes(graph, probes),
            "given-cache": cached,
            "given-links": linked,
        }
        target = scene.required(changed, bad)
        for policy, answers in choices.items():
            records.append(Record(i, str(changed), bad, policy, answers, target))
    return records


def display(records):
    series = {(r.policy, r.block, r.changed, r.bad): r for r in records}
    expected = set(product(POLICIES, range(BLOCKS), map(str, CHANGES), (0, 1)))
    if len(records) != len(expected) or set(series) != expected:
        raise ValueError("Incomplete, unexpected or duplicate record")
    print(f"Strict on all {len(FORKS)} probe vectors in both devaluations; counts out of {BLOCKS}.")
    print("policy         unchanged    room0    room1    all")
    for policy in POLICIES:
        passes = [
            {i for i in range(BLOCKS) if all(series[policy, i, str(c), b].passed for b in (0, 1))}
            for c in CHANGES
        ]
        p, q, r = map(len, passes)
        print(f"{policy:14}   {p:3d}       {q:3d}      {r:3d}     {len(set.intersection(*passes)):3d}")


def example(i):
    scene = Scene(i)
    print("Sensor positions for fork, relay, food, room, cue, marker, taste:", scene.order)
    print("Sensor flips:", scene.mask, "entry wiring:", scene.entry, "exit wiring:", scene.exit)
    for changed in (None, 0):
        graph = graph_for(scene.tape(changed, 0))
        change = "Unchanged links" if changed is None else f"Relink room {changed}"
        print(f"\n{change}, then devalue food 0.")
        for room in (0, 1):
            start = scene.observe(0, room, 0, 0, 0)
            p = graph.at(start)
            short = tuple(round(v, 3) for v in graph.shorter.at(start).scores)
            long = tuple(round(v, 3) for v in p.scores)
            print(f"Room {room}, cue=0; two-step {short}, three-step {long}")
            for a in (0, 1):
                k = max(range(len(p.outcomes)), key=p.arrival[a].__getitem__)
                d = p.outcomes[k]
                print(f"  {a}: likeliest group {d.conditions}, p={p.arrival[a][k]:.3f}, value={d.value:.3f}")


def main():
    parser = arguments(__doc__)
    run(parser, parser.parse_args(), BLOCKS, block, display, example)


if __name__ == "__main__":
    main()
