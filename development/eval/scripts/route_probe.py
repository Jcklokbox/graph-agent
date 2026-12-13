"""Revalue a destination away from its route. Score only the first unrewarded choice.

From development/: python -m eval.scripts.route_probe --example 0
or python -m eval.scripts.route_probe --workers 4 --save /tmp/routes.csv
"""

import pickle
from dataclasses import dataclass
from itertools import product
from math import prod
from statistics import mean

import numpy as np
from eval.behavior import arguments, run, show, vote
from research.distinctions import Attempt, fit
from research.routes import Routes, plan

BLOCKS, TRIPS, TASTES = 40, 128, 128
CODES = ("plain", "woven")
BRANCHES = (0, 1, None)  # which food loses value; None = sham
FORKS = tuple(product((0, 1), repeat=4))
STATES = tuple(product((0, 1), repeat=5))
POLICIES = ("current", "immediate", "nearest", "raw", "independent", "undated", "routes", "given-roles")


class Scene:
    """The learner sees only five anonymous bits followed by the last reward."""

    def __init__(self, block, code):
        self.block, self.code, self.wiring = block, code, block % 2
        rng = np.random.default_rng([14033, block])
        first = block // 2 % 5
        self.order = (first, *map(int, rng.permutation([j for j in range(5) if j != first])))
        self.flips = tuple(map(int, rng.integers(2, size=5)))
        self.seed = int(np.random.SeedSequence([7301, block]).generate_state(1)[0])
        self.forks = tuple(FORKS[i] for _ in range(TRIPS // 16) for i in rng.permutation(16))
        self.ornaments = [tuple(map(int, row)) for row in rng.integers(2, size=(TRIPS, 3))]
        self.training = rng.random(TRIPS) < 0.9
        self.tastes = tuple(FORKS[i] for _ in range(TASTES // 16) for i in rng.permutation(16))
        self.draws = rng.random(TASTES)
        self.draws[-1] = 0.95  # the previous payoff at the probe is identical in all branches

    def observe(self, logical, reward):
        bits = [0] * 5
        for j, value, flip in zip(self.order, logical, self.flips):
            bits[j] = value ^ flip
        return (*bits, reward)

    def food(self, identity, q, v, noise, reward):
        u = identity ^ v if self.code == "woven" else identity
        return self.observe((0, q, u, v, noise), reward)

    def fork(self, row, reward):
        return self.observe((1, *row), reward)

    def decode(self, bits):
        """For the explicitly privileged four-entry control only."""
        at_fork, q, u, v, _ = (bits[j] ^ f for j, f in zip(self.order, self.flips))
        return at_fork, q, u ^ v if self.code == "woven" else u

    def correct(self, row, bad):
        return "?" if bad is None else str((1 - bad) ^ row[0] ^ self.wiring)


def installed(scene):
    # Keep compiled kernels out of the saved reports and the Routes-only example.
    from graph_agent import Agent

    return Agent(6, 2, 5, scene.seed)


class CommonExperience:
    """Diagnostic only: equal coverage, actual feedback, identical records for both models."""

    def __init__(self, scene):
        from eval.scripts.distal_contact_probe import ActionOverride

        self.current = installed(scene)
        self.current.rng = ActionOverride(self.current.rng)
        self.history = []
        rng = np.random.default_rng([8231, scene.block])
        self.actions = list(map(int, rng.integers(2, size=2 * TRIPS + TASTES)))
        for cue in (0, 1):
            trials = [2 * t for t, row in enumerate(scene.forks) if row[0] == cue]
            for i, t in enumerate(rng.permutation(trials)):
                self.actions[t] = i % 2

    def step(self, x):
        action = self.actions[len(self.history)]
        self.current.rng.force = action
        if self.current.step(x) != action:
            raise AssertionError("Training action was not shared")
        self.pending = x[:-1], action
        return action

    def learn(self, y):
        origin, action = self.pending
        self.current.learn(y)
        self.history.append(Attempt(origin, action, y[-1], y[:-1]))

    def compare(self, x):
        self.current.rng.force = None
        self.current.step(x)
        rewards = fit(self.history, [e.reward for e in self.history], 2, depth=3)
        query = plan(self.history, rewards, x[:-1], depth=3)
        return rewards, {"current": self.current.last_decision.scores, "routes": query.scores}


def acquire(scene, agent):
    visits = [[0, 0], [0, 0]]
    x = scene.fork(scene.forks[0], 0.5)
    for t, (q, *_) in enumerate(scene.forks):
        a = agent.step(x)
        visits[q][a] += 1
        identity = a ^ q ^ scene.wiring
        food = scene.food(identity, *scene.ornaments[t], 0)
        agent.learn(food)  # reaching a food pays nothing yet
        agent.step(food)
        r = int(scene.training[t])  # either action at either food has the same value
        x = scene.fork(scene.forks[t + 1], r) if t + 1 < TRIPS else scene.food(*scene.tastes[0], r)
        agent.learn(x)
    return pickle.dumps((agent, x)), min(map(min, visits))


def expose(scene, trained, bad):
    agent, x = pickle.loads(trained)
    for t, row in enumerate(scene.tastes):
        agent.step(x)
        reward = int(scene.draws[t] < (0.1 if row[0] == bad else 0.9))
        if t + 1 < TASTES:
            x = scene.food(*scene.tastes[t + 1], reward)
            agent.learn(x)
    assert reward == 0
    return pickle.dumps(agent)  # final outcome still pending


def value(rewards, x):
    return max(rewards.locate(x).current.probabilities(a)[1] for a in (0, 1))


def given_roles(scene, history, origin):
    """Privileged association: told the cue and the food code, not the wiring or payoffs."""
    counts = [[0, 0], [0, 0]]
    food = [[0, 0], [0, 0]]
    cue = scene.decode(origin)[1]
    for e in history:
        fork, q, identity = scene.decode(e.origin)
        if fork and q == cue:
            counts[e.action][scene.decode(e.destination)[2]] += 1
        elif not fork:
            food[identity][e.reward] += 1
    values = [(win + 0.5) / (lose + win + 1) for lose, win in food]
    return tuple(sum((n + 0.5) * v for n, v in zip(row, values)) / (sum(row) + 1) for row in counts)


def nearest(history, rewards, origin, action):
    cases = [(sum(i != j for i, j in zip(origin, e.origin)), e) for e in history if e.action == action]
    if not cases:
        return 0.5
    radius = min(d for d, e in cases)
    return mean(value(rewards, e.destination) for d, e in cases if d == radius)


def controls(scene, agent, origin):
    """Change one readout on the routes agent's real tape; these are not free-running rivals."""
    history, rewards, actual = agent.history, agent.model(), agent.last_plan
    labels = [STATES.index(e.destination) for e in history]
    joint = fit(history, labels, len(STATES), depth=3).locate(origin).current
    raw_values = [value(rewards, state) for state in STATES]
    bits = [
        fit(history, [e.destination[j] for e in history], 2, depth=3).locate(origin).current for j in range(5)
    ]
    undated = fit(history, [e.reward for e in history], 2, depth=3, dated=False)
    options = {
        "routes": actual.scores,
        "given-roles": given_roles(scene, history, origin),
        "immediate": actual.now,
        "undated": plan(history, undated, origin, depth=3, dated=False).scores,
    }
    options.update(nearest=[], raw=[], independent=[])
    for a, now in enumerate(actual.now):
        options["nearest"].append(now + nearest(history, rewards, origin, a))
        options["raw"].append(now + sum(p * v for p, v in zip(joint.probabilities(a), raw_values)))
        prediction = sum(
            d.value * prod(bits[j].probabilities(a)[b] for j, b in d.conditions) for d in actual.outcomes
        )
        options["independent"].append(now + prediction)
    return options


def values_changed(scene, rewards, bad):
    """A stringent check: does the model rank the foods themselves correctly?"""
    return all(
        value(rewards, scene.food(1 - bad, *bits, 0)) > value(rewards, scene.food(bad, *bits, 0)) + 1e-10
        for bits in product((0, 1), repeat=3)
    )


@dataclass(frozen=True)
class Record:
    block: int
    code: str
    branch: str
    policy: str
    min_visits: int
    food_test: int | None
    votes: str
    targets: str

    @property
    def passed(self):
        return self.votes == self.targets


def probe(scene, snapshot, bad, visits):
    answers = {}
    food_test = None
    for row in FORKS:
        agent = pickle.loads(snapshot)
        x = scene.fork(row, 0)
        agent.learn(x)
        if isinstance(agent, CommonExperience):
            rewards, options = agent.compare(x)
        else:
            agent.step(x)
            if isinstance(agent, Routes):
                rewards, options = agent.model(), controls(scene, agent, x[:-1])
            else:
                rewards, options = None, {"current": agent.last_decision.scores}
        if bad is not None and rewards is not None:
            food_test = int(values_changed(scene, rewards, bad))
        for name, scores in options.items():
            answers[name] = answers.get(name, "") + vote(scores)
    targets = "".join(scene.correct(row, bad) for row in FORKS)
    for name, votes in answers.items():
        check = food_test if name == "routes" else None
        yield Record(scene.block, scene.code, str(bad), name, visits, check, votes, targets)


def block(i, *, matched=False):
    rows = []
    for code in CODES:
        scene = Scene(i, code)
        actors = (CommonExperience(scene),) if matched else (Routes(5, scene.seed, depth=3), installed(scene))
        for agent in actors:
            trained, visits = acquire(scene, agent)
            for bad in BRANCHES:
                snapshot = expose(scene, trained, bad)
                rows.extend(probe(scene, snapshot, bad, visits))
    return rows


def matched_block(i):
    return block(i, matched=True)


def display(records, policies=POLICIES):
    series = {(r.code, r.policy, r.block, r.branch): r for r in records}
    expected = set(product(CODES, policies, range(BLOCKS), map(str, BRANCHES)))
    if len(records) != len(expected) or set(series) != expected:
        raise ValueError("Incomplete, unexpected or duplicate episode")
    for code in CODES:
        print(f"{code}: each column out of {BLOCKS} blocks, strict on all {len(FORKS)} probes per branch.")
        print("policy       drop0  drop1  both  sham:any  sham:coherent")
        for policy in policies:
            pairs = [[series[code, policy, i, str(b)] for b in BRANCHES] for i in range(BLOCKS)]
            a, b = [sum(rows[j].passed for rows in pairs) for j in range(2)]
            both = sum(x.passed and y.passed for x, y, _ in pairs)
            strict = sum(bool(z.votes.strip(".")) for _, _, z in pairs)
            coherent = sum(z.votes in (x.targets, y.targets) for x, y, z in pairs)
            print(f"{policy:12}  {a:3d}    {b:3d}    {both:3d}     {strict:3d}         {coherent:3d}")
            if policy == "routes":
                print(
                    "  Correct food ranking in both:", sum(x.food_test and y.food_test for x, y, _ in pairs)
                )


def example(i):
    for code in CODES:
        scene = Scene(i, code)
        trained, visits = acquire(scene, Routes(5, scene.seed, depth=3))
        print(
            f"{code}: logical (fork,q,u,v,noise) at {scene.order}, flips={scene.flips}, wiring={scene.wiring}"
        )
        print(f"Least tried cue/action pair: {visits} visits.")
        for bad in BRANCHES:
            agent = pickle.loads(expose(scene, trained, bad))
            x = scene.fork(FORKS[0], 0)
            agent.learn(x)
            move = agent.step(x)
            p = agent.last_plan
            change = "Unchanged food values" if bad is None else f"Devalue food {bad}"
            print(f"\n{change}; fork {x[:-1]}, action {move}, target {scene.correct(FORKS[0], bad)}")
            show(agent.model())
            print("  Destination condition, value and arrival probabilities for action 0 / 1:")
            for d, p0, p1 in zip(p.outcomes, *p.arrival):
                print(f"  {d.conditions} -> {d.value:.3f}; {p0:.3f} / {p1:.3f}")
            for a in (0, 1):
                print(f"  {a}: {p.now[a]:.3f} now + {p.scores[a] - p.now[a]:.3f} next = {p.scores[a]:.3f}")


def main():
    parser = arguments(__doc__)
    parser.add_argument("--matched", action="store_true", help="compare two readouts on balanced experience")
    args = parser.parse_args()
    if args.matched and args.example is not None:
        parser.error("use --matched without --example")
    worker = matched_block if args.matched else block
    policies = ("current", "routes") if args.matched else POLICIES
    run(parser, args, BLOCKS, worker, lambda rows: display(rows, policies), example)


if __name__ == "__main__":
    main()
