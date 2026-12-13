"""What if it could afford just one more observation?

From development/: python -m eval.scripts.inquiry_probe --example 0
Each menu branches from the same history. No probe or branch enters that history.
"""

from dataclasses import dataclass
from itertools import combinations, product
from math import sqrt
from statistics import mean, stdev

import numpy as np
from eval.behavior import arguments, run, vote
from research.distinctions import Attempt, fit, same_partitions
from research.inquiry import forecast

BLOCKS = 512
CASES = tuple(product((0, 1), repeat=4))
MENUS = np.array(tuple(combinations(range(len(CASES)), 2)))
WORLDS = ("selector", "relation", "partly-noise", "prior", "parity3")
PRIMARY = WORLDS[:3]
POLICIES = ("choice", "yoked", "random", "rare", "uncertain", "variable", "greedy", "oracle")


def from_prior(rng, available=(0, 1, 2, 3), depth=2):
    """Diagnostic: sample a world from the actual stationary prior."""
    if not depth or rng.integers(2) == 0:
        n = 1 + rng.integers(2)
        return np.broadcast_to(rng.beta(0.5, 0.5, size=n), (len(CASES), 2))
    j = int(rng.choice(available))
    rest = tuple(k for k in available if k != j)
    left = from_prior(rng, rest, depth - 1)
    right = from_prior(rng, rest, depth - 1)
    return np.where(np.array(CASES)[:, j, None] == 0, left, right)


def layout(block):
    """Same 16 chosen observations, sampled actions and reward uniforms across worlds."""
    rng = np.random.default_rng([34325, block])
    order = rng.permutation(4)
    mask = rng.integers(2, size=4)
    g, x, y, _ = (np.array(CASES)[:, order] ^ mask).T
    direction = block % 2

    def payoffs(target):
        better = target ^ direction
        return np.where(better[:, None] == np.array([0, 1]), 0.8, 0.2)

    worlds = {
        "selector": payoffs(np.where(g, x, y)),
        "relation": payoffs(g ^ x),
        "partly-noise": np.where(g[:, None], payoffs(x), 0.5),
        "prior": from_prior(np.random.default_rng([80540, block])),
        "parity3": payoffs(g ^ x ^ y),
    }
    visits = list(zip(rng.integers(len(CASES), size=16), rng.integers(2, size=16), rng.random(16)))
    return worlds, visits


def expected_payoff(means, truth):
    """Expected payoff at the test, not the payoff of the sample itself."""
    gap = means[..., 1] - means[..., 0]
    p1 = np.where(abs(gap) <= 1e-10, 0.5, gap > 0)
    return ((1 - p1) * truth[:, 0] + p1 * truth[:, 1]).mean(axis=-1)


def consequences(model, truth):
    # The scorer integrates out success and failure using the world's probabilities.
    # Only the scorer receives truth. All selectors use the same posterior readout.
    base = expected_payoff(model.mean, truth)
    yes = expected_payoff(model.joint / model.mean[:, :, None, None], truth)
    no = expected_payoff((model.mean - model.joint) / (1 - model.mean[:, :, None, None]), truth)
    return base, truth * yes + (1 - truth) * no - base


def criteria(model, counts):
    p = model.mean
    second = np.diag(model.joint.reshape(p.size, p.size)).reshape(p.shape)
    return {
        "choice": model.gains(),
        "random": np.zeros_like(p),
        "rare": -counts,
        "uncertain": p * (1 - p),
        "variable": second - p * p,
        "greedy": p,
    }


def allocation(scores):
    """Average ties over the four possible queries per two-context menu."""
    on_menu = scores[MENUS]
    best = on_menu.max(axis=(1, 2), keepdims=True)
    mask = np.abs(on_menu - best) <= 1e-10
    return mask / mask.sum(axis=(1, 2), keepdims=True)


@dataclass(frozen=True)
class Record:
    block: int
    world: str
    before: float
    choice: float
    yoked: float
    random: float
    rare: float
    uncertain: float
    variable: float
    greedy: float
    oracle: float


def experiment(block, world, truth, visits):
    counts = np.zeros_like(truth)
    history = []
    for x, a, u in visits:
        counts[x, a] += 1
        history.append(Attempt(CASES[x], int(a), int(u < truth[x, a]), ()))
    model = forecast(history, CASES)
    weights = {name: allocation(values) for name, values in criteria(model, counts).items()}
    # Yoke the time, action and budget; shuffle which context is sampled.
    weights["yoked"] = np.repeat(weights["choice"].mean(axis=1, keepdims=True), 2, axis=1)
    base, true_gain = consequences(model, truth)
    weights["oracle"] = allocation(true_gain)  # privileged upper bound for this readout
    values = {name: float((w * true_gain[MENUS]).sum(axis=(1, 2)).mean()) for name, w in weights.items()}
    row = Record(block, world, float(base), **values)
    return row, model, true_gain, counts


def block(i):
    worlds, visits = layout(i)
    return [experiment(i, world, table, visits)[0] for world, table in worlds.items()]


def display(rows):
    by_key = {(r.block, r.world): r for r in rows}
    keys = set(product(range(BLOCKS), WORLDS))
    if len(rows) != len(keys) or set(by_key) != keys:
        raise ValueError("Missing or duplicate sample-selection record")
    print("Mean before; difference after one observation (thousandths of one reward).")
    print("world           before" + "".join(f"{p:>11}" for p in POLICIES))
    for world in WORLDS:
        group = [r for r in rows if r.world == world]
        print(
            f"{world:14} {mean(r.before for r in group):.5f}"
            + "".join(f"{1000 * mean(getattr(r, p) for r in group):11.4f}" for p in POLICIES)
        )
    print(
        "Primary three-world average, choice minus control; paired Monte Carlo SE over blocks (same units):"
    )
    for policy in POLICIES[1:]:
        differences = [
            1000 * mean(by_key[i, w].choice - getattr(by_key[i, w], policy) for w in PRIMARY)
            for i in range(BLOCKS)
        ]
        print(f"  {policy:10}: {mean(differences):+.4f} (SE {stdev(differences) / sqrt(BLOCKS):.4f})")


def example(i):
    worlds, visits = layout(i)
    row, model, truth, counts = experiment(i, "selector", worlds["selector"], visits)
    print(
        "One selector, first menu. Success forecasts now, predicted value of a new trial, actual expected gain."
    )
    for x, a in product(MENUS[0], (0, 1)):
        gains = model.gains()
        print(
            f"  {CASES[x]}, action {a}, seen {int(counts[x, a])}: "
            f"p={model.mean[x, a]:.4f}; predicted {gains[x, a]:+.5f}, actual {truth[x, a]:+.5f}"
        )
    print(
        f"Over all {len(MENUS)} menus: expected reward before {row.before:.5f}; "
        f"gain for inquiry {row.choice:+.5f}, yoked {row.yoked:+.5f}, random {row.random:+.5f}."
    )


def preference(means):
    gap = means[..., 1] - means[..., 0]
    return np.where(abs(gap) <= 1e-10, 0, np.sign(gap))


def conflicts(model):
    """Menus selected solely from the learner's beliefs, before consulting the truth."""
    p = model.mean
    yes = model.joint / p[:, :, None, None]
    no = (p - model.joint) / (1 - p[:, :, None, None])
    now = preference(p)
    changes = ((preference(yes) != now) | (preference(no) != now)).any(axis=2)
    uncertain = allocation(p * (1 - p))
    irrelevant = ~((uncertain > 0) & changes[MENUS]).any(axis=(1, 2))
    useful = model.gains()[MENUS].max(axis=(1, 2)) > 1e-10
    return irrelevant & useful


@dataclass(frozen=True)
class Conflict:
    block: int
    world: str
    menus: int
    choice: float
    uncertain: float
    predict: float
    rare: float
    random: float


def conflict_block(i):
    worlds, visits = layout(i)
    rows = []
    for world in PRIMARY:
        _, f, gain, counts = experiment(i, world, worlds[world], visits)
        mask = conflicts(f)
        scores = criteria(f, counts)
        scores["predict"] = f.prediction_gains()

        totals = {
            k: float((allocation(scores[k])[mask] * gain[MENUS][mask]).sum())
            for k in ("choice", "uncertain", "predict", "rare", "random")
        }
        rows.append(Conflict(i, world, int(mask.sum()), **totals))
    return rows


def report_conflicts(rows):
    if len(rows) != BLOCKS * len(PRIMARY) or {(r.block, r.world) for r in rows} != set(
        product(range(BLOCKS), PRIMARY)
    ):
        raise ValueError("Missing or duplicate disagreement record")
    n = sum(r.menus for r in rows)
    print(
        f"Post-hoc: {n} of {len(rows) * len(MENUS)} menus in {len({r.block for r in rows if r.menus})} blocks."
    )
    if n:
        for name in ("choice", "uncertain", "predict", "rare", "random"):
            print(f"{name:<10} gain {sum(getattr(r, name) for r in rows) / n:+.6f}")


def alias_case(wiring):
    """Two physical cues. Copying a wire does not change the four possible stimuli."""
    cases = [tuple(row["AB".index(w)] for w in wiring) for row in product((0, 1), repeat=2)]
    # Only the two cues in agreement have ever been observed.
    history = [
        Attempt(cases[3 * b], a, int(a == b), ()) for _ in range(8) for b, a in product((0, 1), repeat=2)
    ]
    return cases, history


def alias_readouts(cases, history):
    tree = fit(history, [e.reward for e in history], 2, dated=False)
    first, disputed = "", ""
    for x in cases[1:3]:
        answers = []
        for candidate in same_partitions(tree, history, x):
            region = candidate.locate(x).current
            answers.append(vote([region.probabilities(a)[1] for a in (0, 1)]))
        first += answers[0]
        disputed += "!" if {"0", "1"} <= set(answers) else "-"
    f = forecast(history, cases)
    second = "".join(vote(row) for row in f.mean[1:3])
    return first, second, disputed, f


def aliases():
    print("Physical conflicts 01 and 10; wanted 01 if A matters, 10 if B matters.")
    print("After 32 agreements, try action 0 at conflict 01. '.' means no preference.")
    print("Tree / mixture. ! = opposite strict votes with identical cost and training partitions.")
    print("Wires       before         after success    after failure    best gains at 00 / 01")
    for wiring in ("AB", "BA", "AAB", "ABB"):
        cases, initial = alias_case(wiring)
        readings = []
        for answer in (None, 1, 0):
            trial = [] if answer is None else [Attempt(cases[1], 0, answer, ())]
            tree, posterior, dispute, f = alias_readouts(cases, initial + trial)
            readings.append(f"{tree}/{posterior} {dispute}")
            if answer is None:
                together, apart = f.gains()[:2].max(axis=1)
        print(f"{wiring:<7}    " + "        ".join(readings) + f"          {together:.4f} / {apart:.4f}")


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument(
        "--conflicts",
        action="store_true",
        help="post-hoc menus where uncertainty and decision relevance differ",
    )
    parser.add_argument("--aliases", action="store_true", help="copy or permute a redundant sensor")
    args = parser.parse_args()
    if args.aliases:
        if args.example is not None or args.conflicts or args.save:
            parser.error("use --aliases on its own")
        aliases()
    elif args.conflicts:
        if args.example is not None:
            parser.error("--conflicts runs the full comparison")
        run(parser, args, BLOCKS, conflict_block, report_conflicts, example)
    else:
        run(parser, args, BLOCKS, block, display, example)
