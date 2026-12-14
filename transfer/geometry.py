"""A strong but deliberately sensor-only control. No scorer imports or mask hints."""
from graph_agent.routes import ContextAgent


def collapse(words):
    """Select the unique deletion that most reduces the alphabet, else keep it."""
    seen = set(words)
    sizes = [len({w[:k]+w[k+1:] for w in seen}) for k in range(len(words[0]))]
    best = min(sizes)
    return sizes.index(best) if sizes.count(best) == 1 and best < len(seen) else None


class Geometry:
    """First 64 paid steps: keep every sensor. Reindex those same steps once.

    Set one coordinate to zero rather than change the underlying controller's
    dimensionality. The weak assumption is that an apparently extraneous
    coordinate can be forgotten forever. A mirror where it *matters* tests it.
    """
    def __init__(self, n_inputs, n_actions, value_index, seed=0):
        self.args = (n_inputs, n_actions, value_index, seed)
        self.model = ContextAgent(*self.args)
        self.v = value_index
        self.prefix = []
        self.drop = self.pending = None

    def transform(self, x):
        if self.drop is None:
            return x
        k = self.drop + (self.drop >= self.v)
        return x[:k]+(0,)+x[k+1:]

    select = staticmethod(collapse)

    def act(self, x):
        return self.model.step(self.transform(x))

    def step(self, x):
        a = self.act(x)
        self.pending = x, a
        return a

    def learn(self, y):
        x, a = self.pending
        self.model.learn(self.transform(y))
        self.pending = None
        if self.prefix is None:
            return
        self.prefix.append((x, a, y))
        if len(self.prefix) == 64:
            self.drop = self.select([w[:self.v]+w[self.v+1:] for w, _, _ in self.prefix])
            if self.drop is not None:
                self.model = ContextAgent(*self.args)
                for source, chosen, dest in self.prefix:
                    self.act(source)
                    key, _, last = self.model.pending
                    self.model.pending = key, chosen, last
                    self.model.learn(self.transform(dest))
            self.prefix = None
