"""Passive HMM benchmark adapter, not part of action selection."""

from graph_agent.sensory.online_hmm import OnlineHMM


class OnlineHMMPredictor:
    """T1 adapter: predict(x, a) / learn(x, a, y) on the shared stream."""

    KW = {}

    def __init__(self, n, A, v, seed=0):
        self.h = OnlineHMM(n, A, seed=seed, exclude=[v], **self.KW)
        self.started = False

    def predict(self, x, a):
        if not self.started:
            self.h.observe(x)
            self.started = True
        return self.h.predict(a)

    def learn(self, x, a, y):
        self.h.update(a, y)


def make_predictor(name, **kw):
    return type(name, (OnlineHMMPredictor,), {"KW": kw})


def make_decomposer(name, n, actions, value, seed):
    if name in ("decomp", "decompw"):
        from graph_agent.sensory.decompose import Decomposer

        return Decomposer(n, actions, value, seed, windows=name == "decompw")
    from legacy.models.dense_decompose import DenseDecomposer

    return DenseDecomposer(
        n,
        actions,
        value,
        seed,
        windows=True,
        fast={"decompf": True, "decompr": "resid"}.get(name, False),
        conj=name == "decompc",
    )
