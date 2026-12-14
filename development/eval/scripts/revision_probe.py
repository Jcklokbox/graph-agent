"""What supports a new preference? Matched evidence before and after a fork.

From development/: python -m eval.scripts.revision_probe --example 0
"""

import csv
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from eval.behavior import arguments, run
from eval.scripts.quiet_probe import paired
from research.origin_agent import OriginAgent
from research.revision_agent import Plain, RevisionAgent, Starts

N, POST, BRIEF = 48, 48, 5
WORLDS = ("steady", "reverse", "brief", "noisy", "weak", "silent")
POLICIES = ("paths", "fixed", "fade", "direct", "thompson", "revise")


class Fading:
    """Forget 5% of each action's evidence per visit here. No change inference."""

    def __init__(self, _):
        self.view = Plain()
        self.counts = [(0.0, 0.0)] * 2

    def observe(self, action, won):
        self.counts = [
            (0.95 * w + (a == action) * won, 0.95 * n + (a == action)) for a, (w, n) in enumerate(self.counts)
        ]
        rates = tuple((w + 0.5) / (n + 1) for w, n in self.counts)
        self.view = Plain(rates, self.view.visits + 1)


class FadingAgent(RevisionAgent):
    memory_type = Fading


class Direct:
    """No planning. Select by period means or draw from discounted beta counts."""

    def __init__(self, seed, draw):
        self.rng = Random(seed)
        self.by_scene = {}
        self.draw = draw
        self.pending = None

    def step(self, x):
        assert self.pending is None
        place = x[:-1]
        if place not in self.by_scene:
            self.by_scene[place] = Fading(None) if self.draw else Starts()
        m = self.by_scene[place]
        if self.draw:
            a, b = [self.rng.betavariate(w + 0.5, n - w + 0.5) for w, n in m.counts]
        else:
            a, b = m.view.rates
        action = self.rng.randrange(2) if abs(a - b) < 1e-10 else int(b > a)
        self.pending = m, action
        return action

    def learn(self, y):
        m, action = self.pending
        m.observe(action, y[-1])
        self.pending = None


def actor(sensors, seed, policy):
    if policy == "paths":
        return OriginAgent(sensors, seed, pairs=True)
    if policy == "fixed":
        return RevisionAgent(sensors, seed, renewal=0)
    if policy == "fade":
        return FadingAgent(sensors, seed)
    if policy in ("direct", "thompson"):
        return Direct(seed, policy == "thompson")
    if policy == "revise":
        return RevisionAgent(sensors, seed)
    raise ValueError(policy)


def read(path, record):
    with path.open(newline="") as src:
        return [
            record(**{k: record.__annotations__[k](v) for k, v in row.items()}) for row in csv.DictReader(src)
        ]


def main(doc, n, block, display, example, record):
    parser = arguments(doc)
    parser.add_argument("--read", type=Path)
    args = parser.parse_args()
    if args.read:
        if args.example is not None or args.save:
            parser.error("use --read alone")
        display(read(args.read, record))
    else:
        run(parser, args, n, block, display, example)


@dataclass(frozen=True)
class Result:
    tape: int
    policy: str
    world: str
    length: int
    trained: int
    prior: int
    earned: int
    correct: int
    first: int
    last: int


def suffix(i, p, world, incumbent, strength, coins, x, prefix, trace):
    control, before, prior, length = prefix
    agent = deepcopy(control)
    correct, actions, outcomes = [], [], []
    for t, coin in enumerate(coins):
        action = agent.step(x)
        changed = world in ("reverse", "weak") or (world == "brief" and t < BRIEF)
        best = incumbent ^ changed
        prob = strength if action == best else 1 - strength
        if world == "silent":
            best = 1 - incumbent
            prob = strength if action == incumbent else 0.95
        y = int(coin < prob)
        if trace and t < 14:
            offer = agent.last_decision.offer
            print(
                f"{t:2} action {action}, now {tuple(round(v, 3) for v in offer.now)}, {offer.current.plain.explain()}, weight {offer.current.share:.3f}. Then: {y}"
            )
        actions.append(action)
        correct.append(action == best)
        outcomes.append(y)
        x = (*x[:-1], y)
        agent.learn(x)
    row = Result(
        i, p, world, length, before, prior, sum(outcomes), sum(correct), sum(correct[:8]), sum(correct[-16:])
    )
    return row, list(zip(actions, outcomes))


def history(i, p, start=1350000, trace=False, *, factory=actor):
    rng = Random(start + i)
    seed, incumbent = rng.randrange(2**32), rng.randrange(2)
    frame = rng.randrange(2), rng.randrange(2)
    length = rng.randrange(72, 121)
    trials = [rng.random() for _ in range(length + POST)]
    results = {}
    for strength, worlds in [(0.8, WORLDS[:3]), (0.65, WORLDS[3:])]:
        a = factory(2, seed, p)
        x, trained, prior = (*frame, 0.5), 0, 0
        for coin in trials[:length]:
            u = a.step(x)
            prior += u == incumbent
            y = int(coin < (strength if u == incumbent else 1 - strength))
            trained += y
            x = (*frame, y)
            a.learn(x)
        for w in worlds:
            if trace and w == "reverse":
                print(
                    f"Before feedback on the reversal: incumbent {incumbent}, frame {frame}, prefix {length}"
                )
            results[w] = suffix(
                i,
                p,
                w,
                incumbent,
                strength,
                trials[length:],
                x,
                (a, trained, prior, length),
                trace and w == "reverse",
            )
    # Same history entails the same next action, even after the fork
    # until there is an actually observable difference.
    for left, right in [("steady", "reverse"), ("reverse", "brief"), ("noisy", "weak"), ("noisy", "silent")]:
        for (u, y), (v, z) in zip(results[left][1], results[right][1]):
            if u != v:
                raise AssertionError("Different actions before different evidence")
            if y != z:
                if right == "silent" and u == incumbent:
                    raise AssertionError("The incumbent could not reveal this change")
                break
    if results["reverse"][1][:BRIEF] != results["brief"][1][:BRIEF]:
        raise AssertionError("Transient and lasting changes must be indistinguishable at first")
    return [r for r, _ in results.values()]


def block(i):
    return [r for p in POLICIES for r in history(i, p)]


def display(rows):
    by_key = {(r.tape, r.policy, r.world): r for r in rows}
    keys = set(product(range(N), POLICIES, WORLDS))
    if len(rows) != len(keys) or set(by_key) != keys:
        raise ValueError("Missing or repeated fork")
    print("Pre-fork best choice. Then each world: post reward, best choice (first 8, all, last 16).")
    for p in POLICIES:
        print(
            p,
            "pre",
            *(
                f"{mean(by_key[i, p, w].prior / by_key[i, p, w].length for i in range(N)):.3f}"
                for w in ("steady", "noisy")
            ),
        )
        for w in WORLDS:
            group = [by_key[i, p, w] for i in range(N)]
            print(
                f" {w:7}",
                *(
                    f"{mean(getattr(r, k) for r in group) / length:.4f}"
                    for k, length in [("earned", POST), ("first", 8), ("correct", POST), ("last", 16)]
                ),
            )
    print("Revised minus control: post reward per action (paired SE over tapes)")
    for p in POLICIES[:-1]:
        for w in WORLDS:
            d = [(by_key[i, "revise", w].earned - by_key[i, p, w].earned) / POST for i in range(N)]
            print(f" {p:9} {w:7} {paired(d)}, {sum(x > 0 for x in d)} wins / {sum(x == 0 for x in d)} ties")


def example(i):
    for r in history(i, "revise", trace=True):
        print(r)


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
