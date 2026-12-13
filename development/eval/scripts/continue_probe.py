"""What does exploration earn after the first post-change decision?

From development/: python -m eval.scripts.continue_probe --example 0
Continue real choices for 32 trips, without approaching a new test boundary.
Use --tabulated for the small compiled search, --policy to replay one training rule.
"""

from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from itertools import product
from math import sqrt
from statistics import mean, stdev

import numpy as np
from eval.behavior import arguments, run, vote
from eval.scripts.collection_probe import Collector
from eval.scripts.look_probe import BLOCKS, HIGH, KINDS, Look, Tape

TRIPS = 32
POLICIES = ("greedy", "grouped", "exact")


class Intervention(Collector):
    """The off twin is a diagnostic, not a policy that knows when to stop exploring."""

    off = False

    def adjusted(self, x, plan):
        return plan.scores if self.off else super().adjusted(x, plan)


@dataclass(frozen=True)
class Draw:
    cue: int
    hidden: int
    noise: tuple[int, ...]
    bonus: int
    error_draw: float


def stream(block):
    """Independent future randomness, shared between policies, worlds and contrasts within layout."""
    rng = np.random.default_rng([46912, block])
    for _ in range(TRIPS):
        cue, hidden, *noise = map(int, rng.integers(2, size=8))
        yield Draw(cue, hidden, tuple(noise), int(rng.random() < 0.2), rng.random())


def play(agent, scene, kind, high, draws):
    """Act at the last real arrival, then alternate forward steps with exactly one update each."""
    last = agent.history[-1]
    arrival = (*last.destination, last.reward)
    actions = rewards = ""
    for t, draw in enumerate(draws):
        a = agent.step(arrival)
        if t == 0:
            preference = vote(agent.last_decision.scores)
        paid = int(a == scene.inspect)
        bonus = draw.bonus if not paid else 0
        cue = (*scene.observe(1, paid, draw.cue, draw.noise[0]), bonus)
        agent.learn(cue)

        b = agent.step(cue)
        z = scene.food(kind, paid, draw.cue, b, draw.hidden)
        food = (*scene.observe(2, *draw.noise[1:3], z), 0)
        agent.learn(food)

        c = agent.step(food)
        gain = z ^ int(draw.error_draw >= high)
        arrival = (*scene.observe(0, *draw.noise[3:]), gain)
        agent.learn(arrival)
        actions += f"{a}{b}{c}"
        rewards += f"{bonus}{gain}"
    return preference, actions, rewards


@dataclass(frozen=True)
class Record:
    block: int
    kind: str
    high: float
    policy: str
    inspected: int
    train_reward: int
    preference: str
    actions: str  # first, response and feeding action per trip
    rewards: str  # actual bonus and food payoff per trip

    @property
    def paid(self):
        return self.actions[::3].count(str(self.block % 2))

    @property
    def earned(self):
        return self.rewards.count("1") / TRIPS


def study(scene, kind, policy, levels, *, tabulated=False):
    tape = Tape(scene, policy == "greedy", tabulated=tabulated)
    if policy != "greedy":
        tape.learner = Intervention(scene.seed, policy, tabulated=tabulated)
    tape.train(scene, kind)
    earlier = sum(tape.visits[1]), sum(row[2] for row in tape.rows)
    for high in levels:
        branch = deepcopy(tape)
        branch.revalue(scene, high)
        for label in (policy,) if policy == "greedy" else (policy, policy + "-off"):
            actor = deepcopy(branch.learner)
            if label.endswith("-off"):
                actor.off = True
            trial = play(actor, scene, kind, high, stream(scene.block))
            yield Record(scene.block, kind, high, label, *earlier, *trial)


def block(i, policies=POLICIES, tabulated=False):
    scene = Look(i)
    return [r for p, k in product(policies, KINDS) for r in study(scene, k, p, HIGH, tabulated=tabulated)]


def benchmarks(draw):
    """Same luck, two checks: always skip, or know the payoff rates (not the future draw)."""
    skip = informed = 0
    for kind, high in product(KINDS, HIGH):
        correct = draw.error_draw < high
        keep = draw.bonus + int(correct == draw.hidden)
        # When guiding the response is worth paying for, follow the cue correctly.
        skip += keep
        informed += int(correct) if kind == "guide" and high > 0.7 else keep
    count = len(KINDS) * len(HIGH)
    return skip / count, informed / count


def display(rows, policies=POLICIES):
    labels = [tag for p in policies for tag in ((p,) if p == "greedy" else (p, p + "-off"))]
    table = {(r.policy, r.block, r.kind, r.high): r for r in rows}
    keys = set(product(labels, range(BLOCKS), KINDS, HIGH))
    if len(keys) != len(rows) or set(table) != keys:
        raise ValueError("Missing or repeated continuation")
    training = {}
    for r in rows:
        key = r.policy.removesuffix("-off"), r.block, r.kind
        start = (r.inspected, r.train_reward)
        if training.setdefault(key, start) != start:
            raise ValueError("Twins or contrasts diverged before direct revaluation")
        if (
            len(r.actions) != 3 * TRIPS
            or len(r.rewards) != 2 * TRIPS
            or set(r.actions + r.rewards) - {"0", "1"}
        ):
            raise ValueError("Invalid action or reward trajectory")
        if r.preference not in (".", r.actions[0]):
            raise ValueError("The first action contradicted a strict preference")

    print(f"Actual reward per trip over {TRIPS} further trips. Paid rates only for forecast and noise.")
    never, informed = [], []
    for i in range(BLOCKS):
        fixed, known = zip(*(benchmarks(draw) for draw in stream(i)))
        never.append(mean(fixed))
        informed.append(mean(known))
    print(f"Same draws: never inspect {mean(never):.5f}; know rates and best responses {mean(informed):.5f}.")
    print("policy           earned    paid first   paid later    minus never (paired SE)")
    by_block = {}
    for p in labels:
        group = [r for r in rows if r.policy == p]
        irrelevant = [r for r in group if r.kind != "guide"]
        start = [int(int(r.actions[0]) == r.block % 2) for r in irrelevant]
        later = (sum(r.paid for r in irrelevant) - sum(start)) / (len(irrelevant) * (TRIPS - 1))
        by_block[p] = [mean(table[p, i, k, h].earned for k, h in product(KINDS, HIGH)) for i in range(BLOCKS)]
        gap = [a - b for a, b in zip(by_block[p], never)]
        print(
            f"{p:<14}   {mean(r.earned for r in group):.5f}     {mean(start):.4f}       {later:.4f}"
            f"        {mean(gap):+.5f} ({stdev(gap) / sqrt(BLOCKS):.5f})"
        )
    for p, q in (
        ("exact", "greedy"),
        ("grouped", "greedy"),
        ("exact", "exact-off"),
        ("grouped", "grouped-off"),
    ):
        if p in labels and q in labels:
            gap = [a - b for a, b in zip(by_block[p], by_block[q])]
            print(f"{p} minus {q}: {mean(gap):+.5f} (paired SE {stdev(gap) / sqrt(BLOCKS):.5f})")


def example(i, policies=POLICIES, tabulated=False):
    scene = Look(i)
    print(f"Noise only, .9/.1, layout {i}. First actions: {scene.inspect} buys a useless signal.")
    for p in policies:
        for r in study(scene, "noise", p, (0.9,), tabulated=tabulated):
            print(f"{r.policy:<13} {r.actions[::3]}   earned {r.earned:.4f} per trip", flush=True)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--tabulated", action="store_true")
    args = parser.parse_args()
    selected = (args.policy,) if args.policy else POLICIES
    worker = partial(block, policies=selected, tabulated=args.tabulated)
    preview = partial(example, policies=selected, tabulated=args.tabulated)
    run(parser, args, BLOCKS, worker, partial(display, policies=selected), preview)
