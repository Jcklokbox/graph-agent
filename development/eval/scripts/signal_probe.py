"""Would a learner pay to see an answer which changes its next choice?

From development/: python -m eval.scripts.signal_probe --example 0
"""

import csv
from dataclasses import dataclass
from itertools import permutations, product
from pathlib import Path
from random import Random
from statistics import mean, stdev

from eval.behavior import arguments, run
from research.signal_agent import SignalAgent

FRAMES = tuple(permutations(product((0, 1), repeat=2)))
BLOCKS, LENGTH, WINDOW = 96, 640, 80
WORLDS = ("stable", "swap", "forecast", "price", "absent", "appear")
POLICIES = ("retained", "local", "commit", "shared")


@dataclass(frozen=True)
class Trial:
    context: int
    target: int
    dummy: int
    luck: float
    error: float


class Scene:
    """Four interchangeable observations; neither bit has a fixed role."""

    def __init__(self, i):
        self.block = i
        self.frames = FRAMES[i % len(FRAMES)]
        self.paid, self.reverse = i // 24 % 2, i // 48 % 2
        rng = Random(863110 + i)
        self.seed = rng.getrandbits(64)
        self.change = rng.randint(256, 384)
        self.trials = tuple(
            Trial(rng.randrange(2), rng.randrange(2), rng.randrange(2), rng.random(), rng.random())
            for _ in range(LENGTH + 1)
        )

    def terms(self, world, t):
        """Expected free immediate reward; accuracy when buying; uncontrollable forecast."""
        c = self.trials[t].context
        if world in ("one-flip", "both-flip"):
            return 0.7, 1.0, False
        if world == "price":
            return (0.95 if c else 0.55), 0.8, False
        if world in ("absent", "appear"):
            useful = world == "appear" and t >= self.change and c == 1
        elif world in ("stable", "swap", "forecast"):
            useful = c == int(world == "swap" and t >= self.change)
        else:
            raise ValueError(world)
        return 0.7, (1.0 if useful else 0.5), world == "forecast" and not useful


def actor(scene, policy):
    settings = {
        "retained": {"revision": None},
        "local": {"revision": "local"},
        "commit": {"anticipate": False},
        "shared": {},
    }
    return SignalAgent(2, scene.seed, **settings[policy])


@dataclass(frozen=True)
class Episode:
    block: int
    world: str
    policy: str
    change: int
    earned: int
    purchases: int
    matched: float
    early_right: float
    late_right: float
    worthwhile: int
    bought_good: int
    bought_bad: int
    correct_good: int
    false_breaks: int
    later_breaks: int


def episode(scene, world, policy, explain=False, *, agent=None):
    if agent is None:
        agent = actor(scene, policy)
    x = (*scene.frames[scene.trials[0].context], 0.5)
    actions, rewards, good, bought, free_values, paid_values = [], [], [], [], [], []
    for t, trial in enumerate(scene.trials[:-1]):
        first = agent.step(x)
        pay = first == scene.paid
        free, accuracy, uncontrollable = scene.terms(world, t)
        useful = accuracy > free
        signal = trial.dummy
        if accuracy > 0.5:
            signal = trial.target ^ scene.reverse ^ int(trial.error >= accuracy)
            if t >= scene.change and (world == "both-flip" or (world == "one-flip" and not trial.context)):
                signal ^= 1
        r = signal if pay else int(trial.luck < free)
        if explain and t >= LENGTH - WINDOW and pay and useful:
            print(f"{world} trip {t}, buy={scene.paid}. {agent.last_decision.explain()}")
            explain = False
        x = (*scene.frames[2 + trial.context], r)
        agent.learn(x)
        second = agent.step(x)
        z = r if pay and uncontrollable else int(second == trial.target)
        x = (*scene.frames[scene.trials[t + 1].context], z)
        agent.learn(x)
        actions.extend((first, second))
        rewards.extend((r, z))
        good.append(useful)
        bought.append(pay)
        free_values.append(free + 0.5)
        paid_values.append(accuracy + 0.5)

    # Reference: allocate exactly this many purchases uniformly across trips,
    # even granting the reference perfect knowledge of how to use each signal.
    n = sum(bought)
    matched = (LENGTH - n) * mean(free_values) + n * mean(paid_values)
    right = [pay == useful for pay, useful in zip(bought, good)]
    late = range(LENGTH - WINDOW, LENGTH)
    paid_good = [t for t in late if bought[t] and good[t]]
    restarts = getattr(getattr(agent, "signal", agent), "restarts", ())
    rec = Episode(
        scene.block,
        world,
        policy,
        scene.change,
        sum(rewards),
        n,
        round(matched, 6),
        mean(right[scene.change - WINDOW : scene.change]),
        mean(right[-WINDOW:]),
        sum(good[-WINDOW:]),
        len(paid_good),
        sum(bought[-WINDOW:]) - len(paid_good),
        sum(rewards[2 * t + 1] for t in paid_good),
        sum(step <= 2 * scene.change for step, _, _ in restarts),
        sum(step > 2 * scene.change for step, _, _ in restarts),
    )
    return rec, actions, rewards


def block(i):
    scene = Scene(i)
    records = []
    for policy in POLICIES:
        trials = {w: episode(scene, w, policy) for w in WORLDS}
        for before, after in (("stable", "swap"), ("absent", "appear")):
            _, a, y = trials[before]
            _, b, z = trials[after]
            cut = 2 * scene.change
            if a[: cut + 1] != b[: cut + 1] or y[:cut] != z[:cut]:
                raise AssertionError("Future change affected earlier behavior")
        records.extend(record for record, _, _ in trials.values())
    return records


def display(rows):
    by_key = {(r.world, r.policy, r.block): r for r in rows}
    keys = set(product(WORLDS, POLICIES, range(BLOCKS)))
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Missing or repeated signal episode")

    def pct(a, b):
        return f"{100 * a / b:6.1f}" if b else "     -"

    print("Cumulative reward/trip, matched blind EV; late buy rates and correct use (%).")
    print("world    policy    earned   blind  good   bad  use   right pre/post   resets pre/post")
    for w in WORLDS:
        for p in POLICIES:
            group = [by_key[w, p, i] for i in range(BLOCKS)]
            good = sum(r.worthwhile for r in group)
            paid = sum(r.bought_good for r in group)
            print(
                f"{w:8} {p:8} {mean(r.earned for r in group) / LENGTH:7.4f}"
                f" {mean(r.matched for r in group) / LENGTH:7.4f}"
                f"{pct(paid, good)}{pct(sum(r.bought_bad for r in group), WINDOW * BLOCKS - good)}"
                f"{pct(sum(r.correct_good for r in group), paid)}"
                f"  {mean(r.early_right for r in group):6.3f} {mean(r.late_right for r in group):6.3f}"
                f"   {mean(r.false_breaks for r in group):6.2f} {mean(r.later_breaks for r in group):6.2f}"
            )
        for rival in ("retained", "local", "commit", "matched"):
            delta = []
            for i in range(BLOCKS):
                r = by_key[w, "shared", i]
                other = r.matched if rival == "matched" else by_key[w, rival, i].earned
                delta.append((r.earned - other) / LENGTH)
            print(f"  shared - {rival:8} {mean(delta):+.4f} +/- {stdev(delta) / BLOCKS**0.5:.4f} paired SE")


def example(i):
    scene = Scene(i)
    for world in WORLDS:
        record, _, _ = episode(scene, world, "shared", explain=True)
        print(f"{record.earned}/{2 * LENGTH} reward atoms, {record.purchases} probes in {world}")


def read(path):
    with path.open(newline="") as src:
        return [
            Episode(**{k: Episode.__annotations__[k](v) for k, v in row.items()})
            for row in csv.DictReader(src)
        ]


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--read", type=Path)
    args = parser.parse_args()
    if args.read:
        if args.example is not None or args.save:
            parser.error("use --read alone")
        display(read(args.read))
    else:
        run(parser, args, BLOCKS, block, display, example)
