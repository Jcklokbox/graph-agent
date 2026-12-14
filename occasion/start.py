"""First discriminator: can a delayed return depend on an *older* sensor?"""

from collections import deque
from functools import partial
from math import sqrt
from random import Random
from statistics import fmean

from graph_agent.revisit import RevisitAgent, _ties

from journey.controller import RouteAgent
from journey.linked import LinkedAgent
from journey.mix import Project


class Phrase:
    """Write down each arm's recent payoff on a short fragment of distinct states."""

    def __init__(self, d, n, v, seed, width=3, offset=2):
        self.n, self.v = n, v
        self.random = Random(seed)
        self.history = deque(maxlen=width)
        self.queue = deque()
        self.offset = offset
        self.log = {}

    def step(self, x):
        f = x[: self.v] + x[self.v + 1 :]
        if not self.history or self.history[-1] != f:
            self.history.append(f)
            for row in self.queue:
                row[2] -= 1
        row = self.log.setdefault(tuple(self.history), [[0, 0, 0] for _ in range(self.n)])
        ties = _ties(tuple((w + 0.5) / (n + 1) + 0.04 * sqrt(age) for w, n, age in row))
        a = self.random.choice(ties) if len(ties) > 1 else ties[0]
        self.queue.append([row, a, self.offset])
        return a

    def learn(self, y):
        while self.queue and self.queue[0][2] <= 0:
            row, a, _ = self.queue.popleft()
            for k, line in enumerate(row):
                if k == a:
                    w, n, _ = line
                    line[:] = [w * 0.95 + y[self.v], n * 0.95 + 1, 0]
                else:
                    line[2] += 1


def play(seed, mode, build, length=100):
    rng = Random(seed)
    frames = rng.sample([tuple(map(int, format(x, "03b"))) for x in range(8)], 8)
    actor = build(4, 2, 3, seed + 2)
    swap = rng.randrange(2)
    trials = [(rng.randrange(2), rng.randint(1, 4), rng.randint(1, 3)) for _ in range(length + 1)]
    history = []
    old = 0.5
    for i, (cue, pre, post) in enumerate(trials[:-1]):
        path = [cue] + [2] * pre + [3] + [4] * post + [None, trials[i + 1][0]]
        for j in range(len(path) - 1):
            a = actor.step(frames[path[j]] + (old,))
            if path[j] == 3:
                path[-2] = 5 + a
                target = swap if mode == "place" else swap ^ cue
                history.append(int(a == target))
            point = {"direct": pre + 1, "entry": len(path) - 3}.get(mode, len(path) - 2)
            old = (0.87 if history[-1] else 0.13) if j == point else 0.5
            actor.learn(frames[path[j + 1]] + (old,))
    return 100 * fmean(history), 100 * fmean(history[length // 2 :])


if __name__ == "__main__":
    for label, fn in [
        ("linked", LinkedAgent),
        ("thin", partial(Project, thin=True)),
        ("revisit", RevisitAgent),
        ("route", RouteAgent),
        ("write0", partial(Phrase, offset=0)),
        ("write1", partial(Phrase, offset=1)),
        ("write2", Phrase),
    ]:
        print(
            label,
            {
                m: tuple(round(fmean(col), 1) for col in zip(*(play(i, m, fn) for i in range(8))))
                for m in ("direct", "place", "entry", "exit")
            },
            flush=True,
        )
