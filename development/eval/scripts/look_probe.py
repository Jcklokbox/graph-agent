"""Would it give up food for a *useful* look? Matched evidence versus free experience.

Run from development/: python -m eval.scripts.look_probe --example 0
Use --free to let the learner collect its own training history.
"""

from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from itertools import product
from statistics import mean

import numpy as np
from eval.behavior import arguments, run, vote
from research.distinctions import Attempt, fit
from research.routes import Routes, learn_map

BLOCKS = 24
KINDS = ("guide", "forecast", "noise")
HIGH = (0.9, 0.8, 0.6)
POLICIES = ("adapt", "commit", "undated")
BITS = tuple(product((0, 1), repeat=3))


class Look:
    """Three decisions: inspect or keep a bonus, respond to a cue, receive the outcome."""

    def __init__(self, block):
        self.block, self.inspect, self.polarity = block, block % 2, block // 2 % 2
        rng = np.random.default_rng([22817, block])
        self.seed = int(np.random.SeedSequence([9813, block]).generate_state(1)[0])
        self.order = tuple(map(int, rng.permutation(6)))
        self.mask = tuple(map(int, rng.integers(2, size=6)))

        # Balance each action, cue, second action, hidden bit combination.
        # With a free actor the two scripted actions are simply ignored.
        rows = []
        for a, cue, b, hidden in product((0, 1), repeat=4):
            for bonus, error in zip(rng.permutation([1] * 2 + [0] * 8), rng.permutation([1] + [0] * 9)):
                noise = tuple(map(int, rng.integers(2, size=7)))
                rows.append((a, cue, b, hidden, int(bonus), int(error), noise))
        self.training = [rows[i] for i in rng.permutation(len(rows))]

        # Direct outcome sampling. Exactly 80 rewards at each contrast; last reward always 0.
        samples = []
        for outcome in (0, 1):
            for rank in range(80):
                noise = tuple(map(int, rng.integers(2, size=3)))
                samples.append((outcome, rank, noise))
        last = samples.pop(79)
        self.samples = [samples[i] for i in rng.permutation(len(samples))] + [last]

    def observe(self, stage, source, cue, outcome):
        logical = (stage == 0, stage == 1, stage == 2, source, cue, outcome)
        bits = [0] * 6
        for j, b, flip in zip(self.order, logical, self.mask):
            bits[j] = int(b) ^ flip
        return tuple(bits)

    def food(self, kind, inspecting, cue, action, hidden):
        if inspecting and kind == "guide":
            return int(action == (cue ^ self.polarity))
        if inspecting and kind == "forecast":
            return cue ^ self.polarity  # tells the future, but the action cannot change it
        return hidden

    def target(self, kind, high):
        return self.inspect if kind == "guide" and high > 0.7 else 1 - self.inspect


class Tape:
    """Each action is chosen before its outcome. No synthetic event enters real memory."""

    def __init__(self, scene, free, *, tabulated=False):
        self.learner = (
            Routes(6, scene.seed, depth=6, horizon=3, observed_only=True, tabulated=tabulated)
            if free
            else None
        )
        self.rows = []
        self.visits = [[0, 0], [0, 0]]

    def choose(self, origin, scripted):
        if self.learner is None:
            return scripted
        x = (*origin, self.rows[-1][-1] if self.rows else 0.5)
        if self.rows:
            self.learner.learn(x)
        return self.learner.step(x)

    def train(self, scene, kind):
        for first, cue, second, hidden, bonus, error, noise in scene.training:
            start = scene.observe(0, *noise[:3])
            a = self.choose(start, first)
            inspect = int(a == scene.inspect)
            self.rows.append((start, a, 0 if inspect else bonus))

            signal = scene.observe(1, inspect, cue, noise[3])
            b = self.choose(signal, second)
            self.visits[inspect][cue] += 1
            self.rows.append((signal, b, 0))

            z = scene.food(kind, inspect, cue, b, hidden)
            food = scene.observe(2, noise[4], noise[5], z)
            c = self.choose(food, noise[6])
            self.rows.append((food, c, z ^ error))

    def revalue(self, scene, high):
        for outcome, rank, (d, cue, move) in scene.samples:
            x = scene.observe(2, d, cue, outcome)
            a = self.choose(x, move)
            wins = round(80 * (high if outcome else 1 - high))
            self.rows.append((x, a, int(rank < wins)))
        first = scene.observe(0, *BITS[0])
        destinations = [row[0] for row in self.rows[1:]] + [first]
        history = [Attempt(x, a, r, y) for (x, a, r), y in zip(self.rows, destinations)]
        if self.learner is not None:
            self.learner.learn((*first, self.rows[-1][-1]))
            if self.learner.history != history:
                raise AssertionError("Training tape diverged from online experience")
        return history


def model(history, dated=True, *, tabulated=False):
    options = {"depth": 6, "dated": dated, "tabulated": tabulated}
    rewards = fit(history, [e.reward for e in history], 2, **options)
    return learn_map(history, rewards, horizon=3, observed_only=True, **options)


def committed(graph, start):
    """Use exactly the same map, but pick the second action before seeing the signal."""
    p = graph.at(start)
    continuation = [graph.shorter.at(dict(d.conditions)).scores for d in p.outcomes]
    return tuple(
        now + max(sum(w * q[b] for w, q in zip(arrivals, continuation)) for b in (0, 1))
        for now, arrivals in zip(p.now, p.arrival)
    )


@dataclass(frozen=True)
class Record:
    block: int
    kind: str
    high: float
    policy: str
    inspected: int
    train_reward: int
    choices: str
    required: str
    cue_correct: int | None
    expected_return: float

    @property
    def passed(self):
        return self.choices == self.required


def evaluate(scene, kind, high, tape, graph, policy):
    choices = []
    for bits in BITS:
        start = scene.observe(0, *bits)
        scores = committed(graph, start) if policy == "commit" else graph.at(start).scores
        choices.append(vote(scores))

    # Evaluate the plan, not a fictional training rollout. Only useful cues can
    # raise the value of the paid channel above .5. The free one is always .7.
    correct = None
    paid_return = 0.5
    if kind == "guide" and policy != "commit":
        conditional = []
        for cue, noise in product((0, 1), repeat=2):
            x = scene.observe(1, 1, cue, noise)
            b = vote(graph.shorter.at(x).scores)
            conditional.append(0.5 if b == "." else int(b) == (cue ^ scene.polarity))
        correct = int(all(v == 1 for v in conditional))
        paid_return = (1 - high) + mean(conditional) * (2 * high - 1)
    paid = mean(0.5 if a == "." else int(a) == scene.inspect for a in choices)
    return Record(
        scene.block,
        kind,
        high,
        policy,
        sum(tape.visits[1]),
        sum(r for _, _, r in tape.rows),
        "".join(choices),
        str(scene.target(kind, high)) * len(BITS),
        correct,
        paid * paid_return + (1 - paid) * 0.7,
    )


def block(i, free=False, tabulated=False):
    scene = Look(i)
    records = []
    for kind in KINDS:
        tape = Tape(scene, free, tabulated=tabulated)
        tape.train(scene, kind)
        for high in HIGH:
            history = deepcopy(tape).revalue(scene, high)
            graph = model(history, tabulated=tabulated)
            for name in POLICIES:
                reading = model(history, dated=False, tabulated=tabulated) if name == "undated" else graph
                records.append(evaluate(scene, kind, high, tape, reading, name))
    return records


def display(records):
    series = {(r.policy, r.kind, r.high, r.block): r for r in records}
    expected = set(product(POLICIES, KINDS, HIGH, range(BLOCKS)))
    if len(records) != len(expected) or set(series) != expected:
        raise ValueError("Missing or duplicate look record")
    print(f"Strict on all three values and all irrelevant bits. Counts out of {BLOCKS}.")
    print("policy       guide  forecast  noise  all   guide+cue   inspect/training  test EV")
    for policy in POLICIES:
        by_kind = [
            {i for i in range(BLOCKS) if all(series[policy, kind, h, i].passed for h in HIGH)}
            for kind in KINDS
        ]
        cue = sum(all(series[policy, "guide", h, i].cue_correct for h in HIGH) for i in by_kind[0])
        rows = [r for r in records if r.policy == policy]
        g, f, n = map(len, by_kind)
        print(
            f"{policy:10}  {g:4}    {f:4}     {n:4}  {len(set.intersection(*by_kind)):3}   {cue:5}"
            f"          {mean(r.inspected for r in rows):6.2f}/160       {mean(r.expected_return for r in rows):.4f}"
        )


def example(i):
    scene = Look(i)
    print(f"Paid action {scene.inspect}; cue response polarity {scene.polarity}.")
    x = scene.observe(0, *BITS[0])
    for kind in KINDS:
        tape = Tape(scene, False)
        tape.train(scene, kind)
        for high in HIGH:
            graph = model(deepcopy(tape).revalue(scene, high))
            a = scene.inspect
            plan = graph.at(x)
            adaptive = plan.scores
            fixed = committed(graph, x)
            print(
                f"{kind:8} {high:.2f}/{1 - high:.2f}: inspect {adaptive[a]:.3f}, skip {adaptive[1 - a]:.3f}; "
                f"inspect if committed {fixed[a]:.3f}; choose {vote(adaptive)}, target {scene.target(kind, high)}"
            )
            if kind == "guide":
                # Decode a pair of possible cue observations for the reader, not the policy.
                print(f"  Immediate: inspect {plan.now[a]:.3f}, skip {plan.now[1 - a]:.3f}.")
                for cue in (0, 1):
                    signal = scene.observe(1, 1, cue, 0)
                    q = graph.shorter.at(signal).scores
                    print(f"  After cue {cue}: response 0 -> {q[0]:.3f}, 1 -> {q[1]:.3f}; prefer {vote(q)}")


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--free", action="store_true", help="collect experience with the three-step agent")
    parser.add_argument("--tabulated", action="store_true", help="use compiled tabulation for full runs")
    args = parser.parse_args()
    if (args.free or args.tabulated) and args.example is not None:
        parser.error("--example uses the reference search on balanced experience")
    worker = partial(block, free=args.free, tabulated=args.tabulated)
    run(parser, args, BLOCKS, worker, display, example)
