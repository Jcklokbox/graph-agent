"""Does buying an observation pay for itself while the actor is still learning?

From development/: python -m eval.scripts.opportunity_probe --example 0
Add --bridge for the installed Agent and its experimental tie resolvers.
"""

import csv
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from eval.behavior import arguments, run
from eval.scripts.collection_probe import pressure
from research.distinctions import Choice, Distinctions
from research.opportunity import Opportunity, means

CHANGE, END = 60, 120
WORLDS = ("clear", "reversal", "steady", "hidden", "relation", "noise")
LOCAL = ("tree", "now", "two", "six", "count", "sample")
BRIDGE = ("agent", "tie-now", "tie-six")
BLOCKS = {"local": 96, "bridge": 16}


class Scene:
    """Actions do not affect the next frame. One exogenous tape per block."""

    def __init__(self, i):
        self.block = i
        self.seed = int(np.random.SeedSequence([14987, i]).generate_state(1)[0])
        rng = np.random.default_rng([59124, i])
        self.frames = tuple(tuple(map(int, row)) for row in rng.integers(2, size=(END + 1, 4)))
        self.draws = rng.random(END)
        self.initial = i % 2
        self.pair = rng.permutation(4)[:2]

    def rates(self, world, t):
        if world in ("clear", "reversal"):
            flip = world == "reversal" and t >= CHANGE
            a, b = (0.18, 0.82) if flip else (0.82, 0.18)
        elif world in ("steady", "hidden"):
            a, b = 0.65, (0.90 if world == "hidden" and t >= CHANGE else 0.25)
        elif world == "relation":
            j, k = self.pair
            flip = self.frames[t][j] ^ self.frames[t][k]
            a, b = (0.18, 0.82) if flip else (0.82, 0.18)
        elif world == "noise":
            a = b = 0.5
        else:
            raise ValueError(world)
        return (b, a) if self.initial else (a, b)


class Control(Distinctions):
    """Same fitted leaf and separate-action predictive law, different choice rule."""

    def __init__(self, seed, policy):
        super().__init__(4, seed, tabulated=True)
        self.policy = policy

    def scores(self, origin):
        table = self.model().locate(origin).current.counts
        if self.policy == "count":
            bonus = pressure(tuple(map(sum, table)))
            return tuple(p + b for p, b in zip(means(table), bonus))
        if self.policy == "sample":
            return tuple(self.rng.beta(w + 0.5, l + 0.5) for l, w in table)
        raise ValueError(self.policy)


def learner(policy, seed):
    if policy == "tree":
        return Distinctions(4, seed, tabulated=True)
    if policy in ("count", "sample"):
        return Control(seed, policy)
    if policy in ("now", "two", "six"):
        visits = {"now": 1, "two": 2, "six": 6}[policy]
        return Opportunity(4, seed, visits=visits, tabulated=True)
    if policy == "agent":
        from graph_agent import Agent

        return Agent(5, 2, 4, seed)
    if policy in ("tie-now", "tie-six"):
        from research.tie_agent import TieAgent

        return TieAgent(4, seed, visits=1 if policy == "tie-now" else 6, tabulated=True)
    raise ValueError(policy)


@dataclass(frozen=True)
class Episode:
    block: int
    policy: str
    world: str
    earned: int
    expected: float
    second_half: float
    early_paid: int
    late_paid: int
    paid: int
    cost: float
    consulted: int
    revisit: int  # after midpoint, zero-based; END-CHANGE if never


def measure(decision, origin):
    """A payment means going against this leaf's separate-action means, not ground truth."""
    if isinstance(decision, Choice):
        now = means(decision.model.locate(origin).current.counts)
        return max(now) - now[decision.action], True
    plan = getattr(decision, "plan", None)
    offer = getattr(decision, "offer", None) or getattr(plan, "offer", None)
    if offer is not None:
        return offer.cost(decision.action), True
    return 0.0, False


def episode(scene, world, policy, explain=False):
    agent = learner(policy, scene.seed)
    x = (*scene.frames[0], 0.5)
    actions, rewards, expected, costs = [], [], [], []
    consulted = 0
    for t in range(END):
        a = agent.step(x)
        decision = agent.last_decision
        cost, used = measure(decision, x[:-1])
        consulted += used
        if explain and cost > 1e-10:
            print(f"{world} t={t}: {decision.explain()}", flush=True)
            explain = False
        p = scene.rates(world, t)[a]
        reward = int(scene.draws[t] < p)
        actions.append(a)
        rewards.append(reward)
        expected.append(p)
        costs.append(cost)
        x = (*scene.frames[t + 1], reward)
        agent.learn(x)
    paid = [c > 1e-10 for c in costs]
    revisit = next((t for t, a in enumerate(actions[CHANGE:]) if a != scene.initial), END - CHANGE)
    record = Episode(
        scene.block,
        policy,
        world,
        sum(rewards),
        round(mean(expected), 8),
        round(mean(expected[CHANGE:]), 8),
        sum(paid[:30]),
        sum(paid[-30:]),
        sum(paid),
        round(sum(costs), 8),
        consulted,
        revisit,
    )
    return record, actions, rewards


def block(i, panel="local", explain=False):
    scene = Scene(i)
    records = []
    for policy in LOCAL if panel == "local" else BRIDGE:
        trials = {w: episode(scene, w, policy, explain and policy in ("six", "tie-six")) for w in WORLDS}
        for before, after in (("clear", "reversal"), ("steady", "hidden")):
            r, a, y = trials[before]
            s, b, z = trials[after]
            cut = CHANGE
            if after == "hidden":
                if r.revisit != s.revisit:
                    raise AssertionError("A change to the unchosen action leaked")
                cut += s.revisit
            if a[: cut + 1] != b[: cut + 1] or y[:cut] != z[:cut]:
                raise AssertionError("Histories diverged before the first potentially different outcome")
        records.extend(record for record, _, _ in trials.values())
    return records


def display(records, panel, n=None):
    n = BLOCKS[panel] if n is None else n
    policies = LOCAL if panel == "local" else BRIDGE
    indexed = {(r.world, r.policy, r.block): r for r in records}
    expected = set(product(WORLDS, policies, range(n)))
    if set(indexed) != expected or len(records) != len(expected):
        raise ValueError("Missing or repeated episode")
    print(f"{panel}: {n} paired blocks, {END} choices each. Earned and EV per choice.")
    print("world     policy    earned      EV  second    paid early  late  no revisit  consulted")
    for w in WORLDS:
        for p in policies:
            group = [indexed[w, p, i] for i in range(n)]
            missed = str(sum(r.revisit == END - CHANGE for r in group)) if w == "hidden" else "-"
            print(
                f"{w:9} {p:8} {mean(r.earned for r in group) / END:7.4f} "
                f"{mean(r.expected for r in group):7.4f} {mean(r.second_half for r in group):7.4f} "
                f"{mean(r.paid for r in group):7.2f} {mean(r.early_paid for r in group):5.2f} "
                f"{mean(r.late_paid for r in group):5.2f} {missed:11} {mean(r.consulted for r in group):8.2f}"
            )
    if n > 1:
        target = "six" if panel == "local" else "tie-six"
        print(f"{target} minus rival, mean earned per choice over all six worlds; paired SE by block:")
        for rival in policies:
            if rival == target:
                continue
            delta = [
                mean(indexed[w, target, i].earned - indexed[w, rival, i].earned for w in WORLDS) / END
                for i in range(n)
            ]
            print(f"  vs {rival:8} {mean(delta):+.5f} +/- {stdev(delta) / n**0.5:.5f}")


def preview(i, panel):
    for r in block(i, panel, explain=True):
        print(f"{r.world:9} {r.policy:8}: {r.earned}/{END} earned, paid {r.paid}, consulted {r.consulted}")


def read(path):
    with path.open(newline="") as src:
        return [
            Episode(**{k: Episode.__annotations__[k](v) for k, v in row.items()})
            for row in csv.DictReader(src)
        ]


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--bridge", action="store_true")
    parser.add_argument("--read", type=Path)
    args = parser.parse_args()
    panel = "bridge" if args.bridge else "local"
    if args.read:
        if args.example is not None or args.save:
            parser.error("use --read without --example or --save")
        display(read(args.read), panel)
    else:
        run(
            parser,
            args,
            BLOCKS[panel],
            partial(block, panel=panel),
            partial(display, panel=panel),
            partial(preview, panel=panel),
        )
