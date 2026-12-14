"""What if an ordinary learner just credited two successive rewards?

From development/: python -m eval.scripts.return_price --example 0
"""

from pathlib import Path
from random import Random

from eval.scripts.quiet_probe import WORLDS, Result, check_silence, scene_for, summarize
from eval.scripts.revision_probe import main, read
from eval.scripts.revision_quiet import START, N, summary
from eval.scripts.signal_probe import episode
from research.season_agent import SeasonAgent

HISTORY = Path(__file__).resolve().parents[2] / "results/revision/quiet.csv"
POLICIES = ("paths", "myopic", "share", "imagine", "total", "season")


class Total:
    """A two-step foil told the boundaries, not which action buys a clue.

    Sample probabilities for each possible sum 0/1/2 after a first
    action. At the second decision, use immediate counts indexed by
    scene, first action and first outcome. No planning or hidden labels.
    """

    def __init__(self, seed):
        self.rng = Random(seed)
        self.sums = {}
        self.replies = {}
        self.previous = self.pending = None

    def draw(self, counts):
        a, b, c = (self.rng.gammavariate(n + 0.5, 1.0) for n in counts)
        return (b + 2 * c) / (a + b + c)

    def step(self, x):
        if self.pending is not None:
            raise RuntimeError("Missing payoff")
        if self.previous is None:
            group = self.sums.setdefault(x[:-1], [[0.0] * 3 for _ in range(2)])
            left, right = map(self.draw, group)
        else:
            _, first, y = self.previous
            group = self.replies.setdefault((x[:-1], first, y), [[0.0, 0.0], [0.0, 0.0]])
            left, right = ((w + 0.5) / (n + 1) for w, n in group)
        choice = self.rng.randrange(2) if left == right else int(right > left)
        self.pending = group, choice
        return choice

    def learn(self, y):
        if self.pending is None:
            raise RuntimeError("No previous action")
        cells, u = self.pending
        self.pending = None
        if self.previous is None:
            self.previous = cells, u, y[-1]
            return
        group, first, earlier = self.previous
        for row in (*group, *cells):
            for i, n in enumerate(row):
                row[i] = 0.95 * n
        group[first][earlier + y[-1]] += 1
        cells[u][0] += y[-1]
        cells[u][1] += 1
        self.previous = None


def pair(i, p, start=START):
    scene = scene_for(i, start)
    if p not in ("total", "season"):
        raise ValueError(p)
    trials = []
    for w in WORLDS:
        a = Total(scene.seed) if p == "total" else SeasonAgent(2, scene.seed)
        trials.append(episode(scene, w, p, agent=a))
    check_silence(scene, *trials)
    return [summarize(i, scene, t) for t in trials]


def block(i):
    reference = [r for r in read(HISTORY, Result) if r.tape == i]
    return reference + pair(i, "total") + pair(i, "season")


def display(rows):
    summary(rows, POLICIES)


def example(i):
    for r in pair(i, "season"):
        print(r)


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
