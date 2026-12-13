"""Did it fail to infer the cue's use or to collect the evidence?

From development/: python -m eval.scripts.collection_probe --example 0
No arguments: controlled allocation. Add --live greedy, --live grouped or --live exact
for a slower acting policy (the collection pressure never switches off).
With --live, --example 0 previews all nine choices and explains changed preferences.
"""

from copy import copy, deepcopy
from dataclasses import asdict, dataclass
from functools import partial
from itertools import product
from math import log1p, sqrt
from statistics import mean

import numpy as np
from eval.behavior import arguments, run, vote
from eval.scripts.look_probe import BITS, BLOCKS, HIGH, KINDS, Look, Record, Tape, evaluate, model
from research.distinctions import Choice
from research.routes import Routes

AMOUNTS = (0, 20, 40, 80, 120, 140, 160, "random")


def allocation(scene, amount):
    """Nested random sets of trips. No constraint on the cue responses."""
    rng = np.random.default_rng([84120, scene.block])
    n = len(scene.training)
    ranks = rng.permutation(n)
    coins = rng.integers(2, size=(n, 2))
    other = copy(scene)
    other.training = []
    for t, (_, cue, _, hidden, bonus, error, noise) in enumerate(scene.training):
        a, b = map(int, coins[t])
        if amount != "random":
            a = scene.inspect if ranks[t] < amount else 1 - scene.inspect
        other.training.append((a, cue, b, hidden, bonus, error, noise))
    return other


def pressure(counts):
    """Diminishing allowance for an under-tested action. Not a confidence guarantee."""
    return tuple(sqrt(log1p(sum(counts)) / (2 * (n + 1))) for n in counts)


class Collector(Routes):
    """Probe the less tried action unless the expected deficit is too large."""

    def __init__(self, seed, grouping, *, tabulated=False):
        super().__init__(6, seed, depth=6, horizon=3, observed_only=True, tabulated=tabulated)
        if grouping not in ("exact", "grouped"):
            raise ValueError("Unknown sampling context")
        self.grouping = grouping

    def adjusted(self, x, plan):
        if self.grouping == "exact":
            counts = [0, 0]
            for e in self.history:
                if e.origin == x:
                    counts[e.action] += 1
            now = later = pressure(counts)
        else:
            now = pressure(tuple(map(sum, self.model().locate(x).current.counts)))
            later = pressure(tuple(map(sum, plan.routes.locate(x).current.counts)))
        return tuple(v + a + (self.horizon - 1) * b for v, a, b in zip(plan.scores, now, later))

    def scores(self, origin):
        return self.adjusted(origin, self.forecast(origin))

    def _decide(self, origin):
        self.last_plan = self.forecast(origin)
        values = self.adjusted(origin, self.last_plan)
        return Choice(self._pick(values), values, self.model())


@dataclass(frozen=True)
class Result(Record):
    ongoing: str  # first preferences with the exploration allowance still present


@dataclass(frozen=True)
class Live(Result):
    first: int  # real step at the actual first stimulus, including tie-breaking
    responses: str  # continued choices for (cue, distraction) = 00, 01, 10, 11 if relevant
    continued_return: float


def continue_trial(agent, scene, kind, high, preference):
    """Continue the trained actor at the actual end of the tape, without turning off exploration."""
    first = agent.step((*scene.observe(0, *BITS[0]), 0))
    if vote(agent.last_decision.scores) != preference:
        raise AssertionError("The live first decision did not use the reported scores")
    if first != scene.inspect:
        return first, "", 0.7
    if kind != "guide":
        return first, "", 0.5

    # Integrate the four equiprobable signals. Each branch learns exactly one
    # actual transition before choosing, with the full horizon and its own copy
    # of the same pre-signal randomness. No branches are combined in memory.
    replies = ""
    values = []
    for cue, noise in product((0, 1), repeat=2):
        branch = deepcopy(agent)
        signal = (*scene.observe(1, 1, cue, noise), 0)
        branch.learn(signal)
        action = branch.step(signal)
        replies += str(action)
        values.append(high if action == (cue ^ scene.polarity) else 1 - high)
    return first, replies, mean(values)


def study(scene, kind, condition, *, tabulated=False, explain=False):
    live = condition in ("exact", "grouped", "greedy")
    if not live:
        scene = allocation(scene, condition)
    tape = Tape(scene, condition == "greedy", tabulated=tabulated)
    if live and condition != "greedy":
        tape.learner = Collector(scene.seed, condition, tabulated=tabulated)
    tape.train(scene, kind)
    for high in HIGH:
        branch = deepcopy(tape)
        graph = model(branch.revalue(scene, high), tabulated=tabulated)
        frozen = evaluate(scene, kind, high, tape, graph, str(condition))
        if not live:
            yield Result(**asdict(frozen), ongoing="")
            continue
        actor = branch.learner
        ongoing = frozen.choices
        if condition != "greedy":
            ongoing = ""
            for bits in BITS:
                start = scene.observe(0, *bits)
                ongoing += vote(actor.adjusted(start, graph.at(start)))
        first, replies, value = continue_trial(actor, scene, kind, high, ongoing[0])
        if explain and frozen.choices[0] != ongoing[0]:
            # Read the original decision, not a reconstruction after the signal.
            print(f"  {kind} {high:.2f} at arrival: plan + allowance = score")
            for action, (p, score) in enumerate(zip(actor.last_plan.scores, actor.last_decision.scores)):
                print(f"    action {action}: {p:.7f} + {score - p:.7f} = {score:.7f}")
        yield Live(**asdict(frozen), ongoing=ongoing, first=first, responses=replies, continued_return=value)


def block(i, live=None, tabulated=False):
    scene = Look(i)
    conditions = (live,) if live else AMOUNTS
    return [
        record
        for condition in conditions
        for kind in KINDS
        for record in study(scene, kind, condition, tabulated=tabulated)
    ]


def irrelevant_switches(records):
    """Same arrival and map, with or without the sampling allowance. Later choices cannot help."""
    bought = skipped = tied = 0
    for r in records:
        if r.kind == "guide":
            continue
        before, after = r.choices[0], r.ongoing[0]
        if "." in (before, after):
            tied += 1
        elif before != after:
            if before == r.required[0]:  # correct: keep the bonus
                bought += 1
            else:
                skipped += 1
    return bought, skipped, tied


def display(rows, live=None):
    conditions = (live,) if live else tuple(map(str, AMOUNTS))
    by_key = {(r.policy, r.block, r.kind, r.high): r for r in rows}
    keys = {(p, i, w, h) for p in conditions for i in range(BLOCKS) for w in KINDS for h in HIGH}
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Missing or duplicate exposure record")
    print(f"Strict blocks out of {BLOCKS}. Ongoing: inspect/skip only, still exploring.")
    print("allocation   paid   earned/trip  guide  all  all+cue  test EV   ongoing")
    for p in conditions:
        records = [r for r in rows if r.policy == p]
        counts = [0] * 4
        for i in range(BLOCKS):
            group = [r for r in records if r.block == i]
            passed = all(r.passed for r in group)
            counts[0] += all(r.passed for r in group if r.kind == "guide")
            counts[1] += passed
            counts[2] += passed and all(r.cue_correct for r in group if r.kind == "guide")
            counts[3] += all(r.ongoing == r.required for r in group)
        paid = mean(r.inspected for r in records)
        earned = mean(r.train_reward for r in records) / 160
        ev = mean(r.expected_return for r in records)
        print(
            f"{p:<10} {paid:6.1f} {earned:11.4f}  {counts[0]:4} {counts[1]:4}   {counts[2]:4}"
            f"    {ev:.4f}     {counts[3] if live else '-'}"
        )
        if live:
            print(
                f"  Continued first trip from the actual arrival: expected return "
                f"{mean(r.continued_return for r in records):.4f}"
            )
            bought, skipped, tied = irrelevant_switches(records)
            print(
                f"  Forecast or noise, same arrival, allowance off -> on: "
                f"{bought} skip to buy, {skipped} buy to skip, {tied} with a tie."
            )


def example(i, *, live=None, tabulated=False):
    scene = Look(i)
    if live:
        print(f"One layout only: {i}, {live}. Paid action {scene.inspect}; all controls kept.")
        print("signal   high  paid  frozen    ongoing   target  actual  replies  continued EV")
        for kind in KINDS:
            for r in study(scene, kind, live, tabulated=tabulated, explain=True):
                print(
                    f"{kind:8} {r.high:.2f} {r.inspected:4}  {r.choices}  {r.ongoing}"
                    f"     {r.required[0]}       {r.first}      {r.responses or '-':4}    {r.continued_return:.4f}",
                    flush=True,
                )
        return

    print("Same guide, same response actions, different numbers of looks. First preferences:")
    print(
        f"Paid action {scene.inspect}; expected for the contrasts in order: "
        + " ".join(str(scene.target("guide", h)) for h in HIGH)
    )
    for amount in AMOUNTS:
        rows = list(study(scene, "guide", amount, tabulated=tabulated))
        print(f" {amount!s:>7} ({rows[0].inspected:3} paid): " + " ".join(r.choices for r in rows))


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--live", choices=("greedy", "grouped", "exact"))
    parser.add_argument(
        "--tabulated", action="store_true", help="use compiled tabulation for small binary inputs"
    )
    args = parser.parse_args()
    worker = partial(block, live=args.live, tabulated=args.tabulated)
    preview = partial(example, live=args.live, tabulated=args.tabulated)
    run(parser, args, BLOCKS, worker, partial(display, live=args.live), preview)
