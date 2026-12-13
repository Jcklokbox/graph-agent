"""When does the same failed expectation call for a different decision?

Run from development/: python -m eval.scripts.door_probe --workers 4
Use --example 0 for a single, readable decision trace, or --save DIR
to retain all episodes and the summary in a new directory. Synthetic,
exposed diagnostic only. No imported task IDs or labels enter a learner.
"""

import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

import numpy as np
from graph_agent import Agent
from research.revision import Revision

BLOCKS = 60
CHANGE, RETURN, END = 24, 48, 96
WORLDS = ("lapse", "reversal", "signal")
PROBES = tuple(product((0, 1), repeat=2))  # signal, distractor (latent orientation)
FAMILIES = {
    "pool": ("pool",),
    "recent": ("recent",),
    "table": ("table",),
    "no-cue": ("pool", "recent"),
    "no-recent": ("pool", "cue"),
    "mixture": ("pool", "recent", "cue"),
}
POLICIES = ("current", "stay/swap", *FAMILIES)


class StayOrSwap:
    """Stay after success, change doors after failure. No sensor model."""

    def __init__(self, seed):
        self.move = int(np.random.default_rng(seed).integers(2))

    def step(self, x):
        return self.move

    def learn(self, y):
        if not y[-1]:
            self.move = 1 - self.move


def learner(policy, seed):
    if policy == "current":
        return Agent(4, 2, 3, seed)
    if policy == "stay/swap":
        return StayOrSwap(seed)
    return Revision(3, seed, FAMILIES[policy])


class Scene:
    """Generate one matched block. Only observation() and chosen payoff cross the boundary."""

    def __init__(self, block):
        # Fully cross initial action, signal location and signal polarity.
        self.block = block
        self.door = block % 2
        self.sensor = (block // 2) % 3
        self.invert = (block // 6) % 2
        self.distractor = (self.sensor + 1) % 3
        self.seed = int(np.random.SeedSequence([811, block]).generate_state(1)[0])
        rng = np.random.default_rng(np.random.SeedSequence([923, block]))
        self.bits = rng.integers(2, size=(END + 1, 3))
        self.noise = rng.random(END) < 0.2
        # The first signal return is always at RETURN. Remaining values
        # make the second half balanced, but not periodic.
        self.signal = [0] * CHANGE + [1] * (RETURN - CHANGE)
        self.signal += [0, *rng.permutation([0] * 23 + [1] * 24).tolist()]

    def observation(self, t, reward, probe=None):
        bits = self.bits[t].copy()
        if probe is None:
            bit = self.signal[t]
        else:
            bit, distractor = probe
            bits[self.distractor] = distractor
        bits[self.sensor] = bit ^ self.invert
        return (*map(float, bits), float(reward))

    def best(self, world, t, bit):
        if world == "signal":
            return self.door ^ bit
        if world == "reversal":
            return self.door ^ int(t >= CHANGE)
        if world != "lapse":
            raise ValueError(world)
        return self.door

    def payoff(self, world, t, action):
        # At the critical trial the same move has the same surprising outcome
        # in all three worlds. Everywhere else the lapse indicator is shared.
        if t == CHANGE:
            return int(action != self.door)
        right = action == self.best(world, t, self.signal[t])
        return int(right != self.noise[t])


@dataclass(frozen=True)
class Episode:
    block: int
    policy: str
    world: str
    actions: str
    rewards: str
    probes: str
    required: str
    best_on_return: int

    @property
    def passed(self):
        return self.probes == self.required

    @property
    def nuisance_flip(self):
        a, b, c, d = self.probes
        return a != b or c != d

    @property
    def cue_flip(self):
        a, b, c, d = self.probes
        return a != c or b != d

    @property
    def later_payoffs(self):
        return self.rewards[RETURN:].count("1")


def episode(scene, policy, world, trace=None):
    agent = learner(policy, scene.seed)
    x = scene.observation(0, 0.5)
    actions, rewards = [], []
    for t in range(END):
        a = agent.step(x)
        r = scene.payoff(world, t, a)
        actions.append(str(a))
        rewards.append(str(r))
        if trace is not None and t in (CHANGE, CHANGE + 1, RETURN):
            trace.append(dict(t=t, observation=x, decision=asdict(agent.last_decision), reward_after=r))
        if t + 1 < END:
            x = scene.observation(t + 1, r)
            agent.learn(x)

    # The next observation is BOTH the outcome of t=95 and the input at t=96.
    # Branch *before* learn, so that a learner never sees inconsistent sensors.
    # Reuse the same RNG state; probing never feeds back into another trial.
    pending = pickle.dumps(agent)
    predictions, required = [], []
    for signal, nuisance in PROBES:
        query = pickle.loads(pending)
        y = scene.observation(END, r, (signal, nuisance))
        query.learn(y)
        a = query.step(y)
        predictions.append(str(a))
        required.append(str(scene.best(world, END, signal)))
        if trace is not None:
            trace.append(
                dict(t=END, probe=(signal, nuisance), observation=y, decision=asdict(query.last_decision))
            )
    return Episode(
        scene.block,
        policy,
        world,
        "".join(actions),
        "".join(rewards),
        "".join(predictions),
        "".join(required),
        scene.best(world, RETURN, 0),
    )


def block(i):
    scene = Scene(i)
    records = []
    for policy in POLICIES:
        lapse, reversal, cue = runs = [episode(scene, policy, world) for world in WORLDS]
        # Identical information must produce identical behavior until disambiguation.
        if (
            len({e.actions[: CHANGE + 2] for e in runs}) != 1
            or len({e.rewards[: CHANGE + 1] for e in runs}) != 1
        ):
            raise AssertionError("the first failed expectation leaked the world")
        if (
            reversal.actions[: RETURN + 1] != cue.actions[: RETURN + 1]
            or reversal.rewards[:RETURN] != cue.rewards[:RETURN]
            or reversal.best_on_return == cue.best_on_return
        ):
            raise AssertionError("the matched return was not observationally ambiguous")
        records.extend(runs)
    return records


def summarize(records):
    """A block contains both worlds and all its correlated probes; never count those as independent."""
    results = {}
    joint = {}
    n = len({r.block for r in records})
    for policy in POLICIES:
        episodes = {(e.block, e.world): e for e in records if e.policy == policy}
        if len(episodes) != n * len(WORLDS):
            raise ValueError("Incomplete matched series")
        by_world = {}
        for world in WORLDS:
            rows = [episodes[i, world] for i in range(n)]
            by_world[world] = dict(
                all_correct=sum(r.passed for r in rows),
                cue_sensitive=sum(r.cue_flip for r in rows),
                nuisance_sensitive=sum(r.nuisance_flip for r in rows),
                first_return_correct=sum(int(r.actions[RETURN]) == r.best_on_return for r in rows),
                payoff_after_return=sum(r.later_payoffs for r in rows) / (n * (END - RETURN)),
            )
        joint[policy] = {
            i for i in range(n) if episodes[i, "reversal"].passed and episodes[i, "signal"].passed
        }
        results[policy] = dict(
            joint_correct=len(joint[policy]),
            mean_payoff_after_return=mean(row["payoff_after_return"] for row in by_world.values()),
            by_world=by_world,
        )
    for policy in POLICIES:
        results[policy]["joint_only_mixture"] = sorted(joint["mixture"] - joint[policy])
        results[policy]["joint_only_competitor"] = sorted(joint[policy] - joint["mixture"])
    return dict(blocks=n, policies=results)


def display(report):
    print(f"Counts out of {report['blocks']} matched blocks. Payoff: mean over trials 48..95.")
    print("policy       joint  lapse  reversed  signal   payoff     nuisance flips (L/R/S)")
    for name, row in report["policies"].items():
        worlds = [row["by_world"][w] for w in WORLDS]
        cases = [r["all_correct"] for r in worlds]
        flips = "/".join(str(r["nuisance_sensitive"]) for r in worlds)
        print(
            f"{name:12} {row['joint_correct']:>5}  {cases[0]:>5}  {cases[1]:>8}  {cases[2]:>6}"
            f"   {row['mean_payoff_after_return']:.4f}     {flips}"
        )


def example(i):
    scene = Scene(i)
    trace = {}
    for world in WORLDS:
        trace[world] = []
        episode(scene, "mixture", world, trace[world])
    return dict(
        block=i,
        original_door=scene.door,
        signal_index=scene.sensor,
        inverted=scene.invert,
        nuisance_index=scene.distractor,
        trace=trace,
    )


def explain(i):
    """Show the same learner before and after the ambiguity resolves."""
    result = example(i)
    print(
        f"Block {i}: original door {result['original_door']}, signal at sensor {result['signal_index']} "
        f"(inverted: {bool(result['inverted'])})."
    )
    print("All forecasts below are made before receiving the outcome.")
    for world, rows in result["trace"].items():
        print(f"\n{world}:")
        for row in rows:
            decision = row["decision"]
            available = ", ".join(f"{p:.3f}" for p in decision["probabilities"])
            top = max(decision["experts"], key=lambda e: e["weight"])
            bits = "".join(str(int(x)) for x in row["observation"][:-1])
            print(
                f"  t={row['t']:2}, bits {bits}: p=({available}) -> door {decision['action']}; "
                f"largest weight: {top['rule']} ({top['weight']:.3f})"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--example", type=int, help="print the mixture's pre-outcome decisions for one block")
    parser.add_argument("--save", type=Path, help="create a new directory for records and summary")
    parser.add_argument("--json", action="store_true", help="print all rule weights with --example")
    args = parser.parse_args()
    if args.json and args.example is None:
        parser.error("--json requires --example")
    if args.example is not None:
        if not 0 <= args.example < BLOCKS or args.save:
            parser.error("use --example 0..59 without --save")
        if args.json:
            print(json.dumps(example(args.example), indent=2))
        else:
            explain(args.example)
        return
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.save and args.save.exists():
        parser.error("--save needs a new directory")
    if args.workers == 1:
        records = [r for i in range(BLOCKS) for r in block(i)]
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            records = [r for rows in pool.map(block, range(BLOCKS)) for r in rows]
    report = summarize(records)
    display(report)
    if args.save:
        args.save.mkdir(parents=True)
        (args.save / "episodes.jsonl").write_text("".join(json.dumps(asdict(r)) + "\n" for r in records))
        (args.save / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
