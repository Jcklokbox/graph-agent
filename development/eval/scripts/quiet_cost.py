"""What paid for a test: a different answer, or a more attractive guess?

From development/: python -m eval.scripts.quiet_cost --example 0
"""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from eval.behavior import arguments, run
from eval.scripts.quiet_probe import WORLDS, actor, check_silence, paired, read, scene_for, summarize
from eval.scripts.signal_probe import LENGTH, episode
from research.response_agent import ResponseAgent, SharedResponseAgent
from research.signal_agent import BinaryLoop, Option, SignalOffer, Table

N = 48
POLICIES = ("previous", "myopic", "revisit", "anchor", "share", "both")
START = 768000


class Myopic(BinaryLoop):
    """Learn just two immediate reward rates at each observed place."""

    def __init__(self, sensors, seed):
        self.sensors, self.rng, self.sample = sensors, Random(seed), True
        self.pending = self.last_decision = None
        self.counts = {}

    def offer(self, origin, rng=None):
        options = []
        for a in range(2):
            rate = self.counts.get((origin, a), Table())
            p = rate.mean() if rng is None else rate.sample(rng)
            options.append(Option(p, 0.5, 0.5))
        return SignalOffer(origin, None, tuple(options), rng is not None, False)

    def _record(self, origin, action, won, destination):
        self.counts.setdefault((origin, action), Table()).observe(won)


def make(sensors, seed, policy):
    if policy in ("previous", "revisit"):
        return actor(sensors, seed, policy)
    if policy == "myopic":
        return Myopic(sensors, seed)
    if policy == "anchor":
        return ResponseAgent(sensors, seed, anchor=True)
    if policy in ("share", "both"):
        return SharedResponseAgent(sensors, seed, anchor=policy == "both")
    raise ValueError(policy)


def pair(i, scene, policy):
    trials = [episode(scene, w, policy, agent=make(2, scene.seed, policy)) for w in WORLDS]
    check_silence(scene, *trials)
    return [summarize(i, scene, t) for t in trials]


def block(i):
    scene = scene_for(i, START)
    return [t for p in POLICIES for t in pair(i, scene, p)]


def adjusted(r):
    """Subtract the known price, keep actual use of purchased, informative answers.

    Unbiased here because the first choice precedes this trip's independent
    coins and all other second choices have success probability one half.
    For evaluation only; no policy sees this quantity or the terms.
    """
    benefit = r.uses - 0.5 * r.later if r.world == "appear" else 0
    return 1.2 + (benefit - 0.2 * r.purchases) / LENGTH


def display(rows):
    by_key = {(r.tape, r.policy, r.world): r for r in rows}
    keys = set(product(range(N), POLICIES, WORLDS))
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Missing or repeated cost trial")
    print("Reward/trip, price-adjusted check, buys/tape, late buy %, tapes never back.")
    for w in WORLDS:
        for p in POLICIES:
            group = [by_key[i, p, w] for i in range(N)]
            bought = sum(r.late for r in group)
            possible = sum(r.late_possible for r in group)
            print(
                f"{w:7} {p:8} {mean(r.earned for r in group) / LENGTH:.4f} "
                f"{mean(map(adjusted, group)):.4f} {mean(r.purchases for r in group):6.1f} "
                f"{100 * bought / possible:6.1f} {sum(not r.later for r in group)}/{N}"
            )
    print("Actual reward/trip: both minus rival, paired SE.")
    for p in POLICIES[:-1]:
        d = [
            [(by_key[i, "both", w].earned - by_key[i, p, w].earned) / LENGTH for i in range(N)]
            for w in WORLDS
        ]
        print(
            f"{p:8} absent {paired(d[0])}, appear {paired(d[1])}, balanced {paired(list(map(mean, zip(*d))))}"
        )


@dataclass
class Witness:
    """Read-only observer of a pre-outcome choice. No task information enters the actor."""

    actor: object
    decisions: list

    def step(self, x):
        action = self.actor.step(x)
        self.decisions.append(self.actor.last_decision)
        return action

    def learn(self, y):
        self.actor.learn(y)


def example(i):
    scene = scene_for(i, START)
    observer = Witness(make(2, scene.seed, "both"), [])
    row, actions, rewards = episode(scene, "appear", "both", agent=observer)
    print(row)
    for t in range(scene.change, LENGTH):
        decision = observer.decisions[2 * t]
        if scene.trials[t].context != 1 or decision.action != scene.paid:
            continue
        prices = decision.offer.mean_scores
        if prices[scene.paid] + 1e-10 >= prices[1 - scene.paid]:
            continue
        print(f"First post-change check contrary to the mean, zero-based trip {t}:")
        print(decision.explain())
        print(
            f"Then saw reward {rewards[2 * t]}, chose {actions[2 * t + 1]} and earned {rewards[2 * t + 1]}."
        )
        return
    print("No post-change check overruled a strict mean preference on this tape.")


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--read", type=Path)
    args = parser.parse_args()
    if args.read:
        if args.example is not None or args.save:
            parser.error("use --read alone")
        display(read(args.read))
    else:
        run(parser, args, N, block, display, example)
