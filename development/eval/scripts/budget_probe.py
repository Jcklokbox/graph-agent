"""Does the advantage of choosing *one* observation survive a whole life of doing it?

From development/: python -m eval.scripts.budget_probe --example 0
Every trial offers two stimuli. Choose which one to sample and which action to try.
"""

from dataclasses import dataclass
from functools import partial
from itertools import product
from math import sqrt
from statistics import mean, stdev

import numpy as np
from eval.behavior import arguments, run
from eval.scripts.inquiry_probe import CASES, MENUS, PRIMARY, WORLDS, expected_payoff, layout
from research.distinctions import Attempt
from research.inquiry import forecast

BLOCKS = 256
BUDGETS = (32, 64)
ORIGINAL = ("choice", "yoked", "random", "rare", "predict", "greedy")
POLICIES = (*ORIGINAL, "assigned")


@dataclass(frozen=True)
class Record:
    block: int
    world: str
    policy: str
    samples: int
    earned: int
    prospects: float
    error: float
    locations: str
    actions: str


@dataclass(frozen=True)
class Schedule:
    menus: np.ndarray
    draws: np.ndarray
    tie: np.ndarray
    shuffle: np.ndarray


def schedule(i):
    rng = np.random.default_rng([37528, i])
    n = max(BUDGETS)
    return Schedule(
        MENUS[rng.integers(len(MENUS), size=n)],
        rng.random((n, len(CASES), 2)),
        rng.random(n),
        rng.integers(2, size=n),
    )


def best(candidates, coin):
    ties = np.flatnonzero(candidates >= candidates.max() - 1e-10)
    return int(ties[int(coin * len(ties))])


def choose(policy, menu, belief, counts, coin):
    """No outcomes, hints about the world, or remaining budget enter the choice."""
    if policy == "random":
        return divmod(int(4 * coin), 2)
    if policy == "rare":
        values = -counts
    elif policy == "choice":
        values = belief.gains()
    elif policy == "predict":
        values = belief.prediction_gains()
    elif policy == "greedy":
        values = belief.mean
    else:
        raise ValueError(f"Unknown selector: {policy}")
    return divmod(best(values[menu], coin), 2)


def episode(i, world, policy, truth, tape, yoked=None):
    rows = []
    history = []
    counts = np.zeros((len(CASES), 2), dtype=int)
    locations, actions = "", ""
    belief = None
    for t, menu in enumerate(tape.menus):
        if policy == "yoked":
            side, action = int(tape.shuffle[t]), int(yoked[t])
        else:
            if policy not in ("random", "rare") and belief is None:
                belief = forecast(history, CASES)
            if policy == "assigned":
                # Same random location as the yoked intervention. Unlike it,
                # choose the action adaptively from this learner's own history.
                side = int(tape.shuffle[t])
                action = best(belief.gains()[menu[side]], tape.tie[t])
            else:
                side, action = choose(policy, menu, belief, counts, tape.tie[t])
        x = menu[side]
        reward = int(tape.draws[t, x, action] < truth[x, action])
        history.append(Attempt(CASES[x], action, reward, ()))
        counts[x, action] += 1
        locations += str(side)
        actions += str(action)
        belief = None

        if len(history) in BUDGETS:
            belief = forecast(history, CASES)
            score = expected_payoff(belief.mean, truth)
            error = np.mean((truth - belief.mean) ** 2)
            rows.append(
                Record(
                    i,
                    world,
                    policy,
                    len(history),
                    sum(e.reward for e in history),
                    float(score),
                    float(error),
                    locations,
                    actions,
                )
            )
    return rows


def block(i, policies=POLICIES):
    worlds, _ = layout(512 + i)
    tape = schedule(i)
    records = []
    for world, truth in worlds.items():
        chooser = episode(i, world, "choice", truth, tape)
        records.extend(chooser)
        for policy in policies[1:]:
            copied = chooser[-1].actions if policy == "yoked" else None
            records.extend(episode(i, world, policy, truth, tape, copied))
    return records


def display(rows, policies=POLICIES):
    by_key = {(r.samples, r.policy, r.block, r.world): r for r in rows}
    keys = set(product(BUDGETS, policies, range(BLOCKS), WORLDS))
    if len(rows) != len(keys) or set(by_key) != keys:
        raise ValueError("Missing or duplicate budget record")
    for n, i, w in product(BUDGETS, range(BLOCKS), WORLDS):
        if by_key[n, "choice", i, w].actions != by_key[n, "yoked", i, w].actions:
            raise ValueError("Yoked histories have different action schedules")
        if (
            "assigned" in policies
            and by_key[n, "assigned", i, w].locations != by_key[n, "yoked", i, w].locations
        ):
            raise ValueError("Randomly assigned locations differ")
    for n in BUDGETS:
        print(f"After {n} samples. Primary means; paired SEs over {BLOCKS} blocks.")
        print(
            "selection  test EV   earned  error    choice minus selection  "
            + " ".join(f"{w:>13}" for w in WORLDS)
        )
        for p in policies:
            group = [r for r in rows if r.samples == n and r.policy == p]
            main = [r for r in group if r.world in PRIMARY]
            diff = [
                mean(by_key[n, "choice", i, w].prospects - by_key[n, p, i, w].prospects for w in PRIMARY)
                for i in range(BLOCKS)
            ]
            test = mean(r.prospects for r in main)
            earned = mean(r.earned / n for r in main)
            error = mean(r.error for r in main)
            print(
                f"{p:<9} {test:7.4f}  {earned:7.4f} {error:7.4f}"
                f"  {mean(diff):+8.5f} (SE {stdev(diff) / sqrt(BLOCKS):.5f})     "
                + " ".join(f"{mean(r.prospects for r in group if r.world == w):13.4f}" for w in WORLDS)
            )


def example(i):
    worlds, _ = layout(512 + i)
    tape = schedule(i)
    world = "selector"
    first = episode(i, world, "choice", worlds[world], tape)
    other = episode(i, world, "yoked", worlds[world], tape, first[-1].actions)
    for left, right in zip(first, other):
        print(f"Budget {left.samples}: same actions {left.actions}")
        for r in (left, right):
            print(
                f"  {r.policy} locations {r.locations}: collected {r.earned}/{r.samples}, "
                f"expected return at test {r.prospects:.4f}"
            )


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--original", action="store_true", help="repeat the original six selectors")
    args = parser.parse_args()
    policies = ORIGINAL if args.original else POLICIES
    run(parser, args, BLOCKS, partial(block, policies=policies), partial(display, policies=policies), example)
