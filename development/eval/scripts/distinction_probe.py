"""An exposed test: do learned preferences survive irrelevant novelty?

From development/: python -m eval.scripts.distinction_probe --example 0
or python -m eval.scripts.distinction_probe --workers 4 --save /tmp/direct.csv
"""

import pickle
from dataclasses import dataclass
from itertools import product
from statistics import mean

import numpy as np
from eval.behavior import arguments, run, show, vote
from research.distinctions import Distinctions
from research.revision import Revision

BLOCKS, CHANGE, END = 48, 128, 192
WORLDS = ("constant", "reversal", "cue", "relation", "selector", "noise")
POLICIES = ("current", "pool", "recent", "table", "mixture", "nearest", "fixed", "one", "undated", "tree")
PATTERNS = tuple(product((0, 1), repeat=6))
TRAIN = tuple(row for row in PATTERNS if sum(row[3:]) % 2 == 0)
TEST = tuple(row for row in PATTERNS if sum(row[3:]) % 2 == 1)


class Scene:
    """One block: same sensory sequence and potential-outcome noise for every policy."""

    def __init__(self, block):
        self.block = block
        self.door = block % 2
        first = block // 2 % 6
        rng = np.random.default_rng([9021, block])
        rest = rng.permutation([j for j in range(6) if j != first])
        self.order = (first, *map(int, rest))
        self.invert = tuple(map(int, rng.integers(2, size=6)))
        self.train = tuple(TRAIN[i] for _ in range(END // len(TRAIN)) for i in rng.permutation(len(TRAIN)))
        self.draws = rng.random(END)
        self.seed = int(np.random.SeedSequence([1307, block]).generate_state(1)[0])

    def observation(self, row, reward):
        bits = [0] * 6
        for j, value, invert in zip(self.order, row, self.invert):
            bits[j] = value ^ invert
        return (*bits, reward)

    def best(self, world, row, t):
        g, x, y = row[:3]
        if world == "noise":
            return None
        switch = {
            "constant": 0,
            "reversal": int(t >= CHANGE),
            "cue": g,
            "relation": g ^ x,
            "selector": x if g else y,
        }[world]
        return self.door ^ switch

    def payoff(self, world, t, action):
        target = self.best(world, self.train[t], t)
        if target is None:
            return int(self.draws[t] < 0.5)
        return int((action == target) != (self.draws[t] < 0.2))


class Nearest:
    """A serious shortcut here: every one-bit training neighbour preserves the task bits."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.counts = {}

    def step(self, x):
        key = x[:-1]
        if key in self.counts:
            rows = [self.counts[key]]
        elif self.counts:
            distance = {k: sum(i != j for i, j in zip(key, k)) for k in self.counts}
            radius = min(distance.values())
            rows = [self.counts[k] for k, d in distance.items() if d == radius]
        else:
            rows = []
        self.scores = tuple(
            (sum(r[a][1] for r in rows) + 0.5) / (sum(sum(r[a]) for r in rows) + 1) for a in (0, 1)
        )
        left, right = self.scores
        a = int(self.rng.integers(2)) if left == right else int(right > left)
        self.pending = key, a
        return a

    def learn(self, y):
        key, a = self.pending
        table = self.counts.setdefault(key, [[0, 0], [0, 0]])
        table[a][y[-1]] += 1


def learner(policy, seed):
    # Saved reports and the small tree example need no compiled agent or writable cache.
    if policy == "current":
        from graph_agent import Agent

        return Agent(7, 2, 6, seed)
    if policy == "nearest":
        return Nearest(seed)
    options = {"one": {"depth": 1}, "undated": {"dated": False}, "fixed": {"fixed": True}, "tree": {}}
    if policy in options:
        return Distinctions(6, seed, **options[policy])

    from eval.scripts.door_probe import FAMILIES

    return Revision(6, seed, FAMILIES[policy])


def scores(agent):
    if isinstance(agent, Nearest):
        return agent.scores
    if isinstance(agent, Revision):
        return agent.last_decision.probabilities
    return agent.last_decision.scores


@dataclass(frozen=True)
class Episode:
    block: int
    policy: str
    world: str
    payoff: int
    late: int
    votes: str
    targets: str
    brier: float | None

    @property
    def passed(self):
        return self.votes == self.targets

    @property
    def nuisance(self):
        # Four nuisance settings per task pattern, always adjacent in TEST.
        return any(len(set(self.votes[i : i + 4])) > 1 for i in range(0, len(TEST), 4))


def episode(scene, policy, world, trace=None):
    agent = learner(policy, scene.seed)
    actions, rewards, losses = [], [], []
    for t, row in enumerate(scene.train):
        x = scene.observation(row, rewards[-1] if t else 0.5)
        if t:
            agent.learn(x)
        a = agent.step(x)
        actions.append(a)
        reward = scene.payoff(world, t, a)
        rewards.append(reward)
        if policy != "current":  # two-step plan scores are not probabilities
            losses.append((scores(agent)[a] - reward) ** 2)

    # Branch before the final learn; no variant observes another probe or its outcome.
    snapshot = pickle.dumps(agent)
    votes, targets = [], []
    for row in TEST:
        probe = pickle.loads(snapshot)
        y = scene.observation(row, rewards[-1])
        probe.learn(y)
        probe.step(y)
        votes.append(vote(scores(probe)))
        target = scene.best(world, row, END)
        targets.append("?" if target is None else str(target))
        if trace is not None and len(votes) == 1:
            trace.append(probe.last_decision)

    result = Episode(
        scene.block,
        policy,
        world,
        sum(rewards),
        sum(rewards[CHANGE:]),
        "".join(votes),
        "".join(targets),
        mean(losses) if losses else None,
    )
    return result, actions[: CHANGE + 1], rewards[:CHANGE]


def block(i):
    scene = Scene(i)
    records = []
    for policy in POLICIES:
        outcomes = [episode(scene, policy, world) for world in WORLDS]
        if outcomes[0][1:] != outcomes[1][1:]:
            raise AssertionError("Reversal leaked before the first differing outcome")
        records.extend(record for record, _, _ in outcomes)
    return records


def display(records):
    series = {(r.policy, r.world, r.block): r for r in records}
    expected = set(product(POLICIES, WORLDS, range(BLOCKS)))
    if len(records) != len(expected) or set(series) != expected:
        raise ValueError("Incomplete, unexpected or duplicate episode")
    print(
        f"Strict on all {len(TEST)} probes; counts out of {BLOCKS}. Late: reward on trials {CHANGE}..{END - 1}."
    )
    print("policy     const rev cue rel sel both  late    rev     nuisance  noise:any/cue  noise:Brier")
    for policy in POLICIES:
        rows = {w: [series[policy, w, i] for i in range(BLOCKS)] for w in WORLDS}
        tasks = [r for w in WORLDS[:-1] for r in rows[w]]
        both = sum(a.passed and b.passed for a, b in zip(rows["relation"], rows["selector"]))
        counts = " ".join(f"{sum(r.passed for r in rows[w]):3d}" for w in WORLDS[:-1])
        pay = mean(r.late for r in tasks) / (END - CHANGE)
        rev = mean(r.late for r in rows["reversal"]) / (END - CHANGE)
        noise = rows["noise"]
        any_vote = sum(r.votes.strip(".") != "" for r in noise)
        cue = sum(len(set(r.votes)) > 1 for r in noise)
        brier = "-" if policy == "current" else f"{mean(r.brier for r in noise):.4f}"
        print(
            f"{policy:10}  {counts}  {both:3d}  {pay:.4f}  {rev:.4f}   {sum(r.nuisance for r in tasks):3d}"
            f"          {any_vote:2d}/{cue:<2d}      {brier}"
        )


def example(i):
    scene = Scene(i)
    print(
        "Sensor indices for g,x,y then nuisances:", scene.order, "flips:", scene.invert, "bias:", scene.door
    )
    for world in WORLDS:
        trace = []
        result, _, _ = episode(scene, "tree", world, trace)
        print(f"\n{world}: strict votes (. = no strict margin) {result.votes}, target {result.targets}")
        show(trace[0].model)


def doors():
    """Bridge to the older exposed design; report realized actions as well as strict preferences."""
    from eval.scripts import door_probe as old

    passed, strict, payoffs = [], [], []
    for i in range(old.BLOCKS):
        scene = old.Scene(i)
        cases, clear = [], []
        for world in old.WORLDS:
            agent = Distinctions(3, scene.seed)
            r = 0.5
            for t in range(old.END):
                x = scene.observation(t, r)
                if t:
                    agent.learn(x)
                a = agent.step(x)
                r = scene.payoff(world, t, a)
                if t >= old.RETURN:
                    payoffs.append(r)
            snapshot = pickle.dumps(agent)
            votes, actions, targets = [], [], []
            for p in old.PROBES:
                query = pickle.loads(snapshot)
                y = scene.observation(old.END, r, p)
                query.learn(y)
                actions.append(str(query.step(y)))
                votes.append(vote(scores(query)))
                targets.append(str(scene.best(world, old.END, p[0])))
            cases.append(actions == targets)
            clear.append(votes == targets)
        passed.append(cases)
        strict.append(clear)
    for name, rows in (("chosen", passed), ("strict", strict)):
        print(name, "L/R/S", tuple(map(sum, zip(*rows))), "joint", sum(r and s for _, r, s in rows))
    print("Mean real late reward", mean(payoffs))


def main():
    parser = arguments(__doc__)
    parser.add_argument("--doors", action="store_true", help="repeat the older exposed three-world probe")
    args = parser.parse_args()
    if args.doors:
        if args.example is not None or args.save:
            parser.error("use --doors by itself")
        doors()
        return
    run(parser, args, BLOCKS, block, display, example)


if __name__ == "__main__":
    main()
