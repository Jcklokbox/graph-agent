"""Small independent controllers that do not import the project."""

from random import Random


class Coin:
    def __init__(self, seed):
        self.rng = Random(seed)

    def step(self, x):
        return self.rng.randrange(2)

    def learn(self, y):
        pass


class Discount(Coin):
    def __init__(self, seed):
        super().__init__(seed)
        self.table = {}

    def step(self, x):
        self.rows = self.table.setdefault(x[:-1], [[0.0, 0.0], [0.0, 0.0]])
        samples = [self.rng.betavariate(0.5 + w, 0.5 + l) for w, l in self.rows]
        self.action = int(samples[1] > samples[0])
        return self.action

    def learn(self, y):
        for row in self.rows:
            row[0] *= 0.95
            row[1] *= 0.95
        self.rows[self.action][1 - y[-1]] += 1


class TwoStep(Coin):
    def __init__(self, seed):
        super().__init__(seed)
        self.table = {}
        self.pending = None

    def step(self, x):
        self.row = self.table.setdefault(x[:-1], [0.95, 0.95])
        a, b = self.row
        self.action = self.rng.randrange(2) if self.rng.random() < 0.10 or a == b else int(b > a)
        return self.action

    def learn(self, y):
        if self.pending is not None:
            row, u, reward = self.pending
            row[u] += 0.20 * (reward + 0.90 * y[-1] - row[u])
        self.pending = self.row, self.action, y[-1]
