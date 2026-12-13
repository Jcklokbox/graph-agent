"""Discover process groups without searching the dense sensor graph (§3).

Each group mixes small hidden Markov models and optionally a window model.
A bounded neighbour bank proposes pairs. A merge competes with *both* the
warm separate predictors and a fresh separate pair. Only their prequential
scores, not the proposal ranking, decide whether to merge.
"""

from __future__ import annotations

import numpy as np

from graph_agent.sensory.discovery import NeighborBank
from graph_agent.sensory.kernels import binary_dependency_scores
from graph_agent.sensory.online_hmm import PackedHMM

KS = (2, 3, 4, 6)
M = 6  # maximum simultaneous merge trials
GROUP_WIDTH = 6
LAGS = 4


class Window:
    """Window family: Laplace counts per (last WIN observations of the group, action) with
    back-off to the longest window seen >= MIN times (as eval.predictive.MarkovK, restricted
    to the group's channels); channels conditionally independent given the window. Shares
    the OnlineHMM interface used by GroupModel (observe / predictive / update)."""

    WIN, MIN = 4, 8

    def __init__(self, m, A):
        self.m, self.t, self.hist = m, {}, []
        self._key_cache = {}

    def observe(self, x0):
        self.hist = [tuple(np.asarray(x0) > 0.5)]
        self._key_cache.clear()

    def _keys(self, a):
        key = self._key_cache.get(a)
        if key is None or key[0] is not self.hist:
            h = self.hist[-self.WIN :]
            key = self._key_cache[a] = (self.hist, [(tuple(h[-j:]), a) for j in range(1, len(h) + 1)])
        return key[1]

    def marg(self, a):
        best = None
        for key in self._keys(a):
            c = self.t.get(key)
            if c is not None and (best is None or c[1] >= self.MIN):
                best = c
        return np.full(self.m, 0.5) if best is None else (best[0] + 1.0) / (best[1] + 2.0)

    def update(self, a, y):
        z = np.asarray(y) > 0.5
        for key in self._keys(a):
            c = self.t.get(key)
            if c is None:
                c = self.t[key] = [np.zeros(self.m), 0.0]
            c[0] += z
            c[1] += 1.0
        self.hist = (self.hist + [tuple(z)])[-self.WIN :]


class GroupModel:
    """Posterior mixture over model families on a fixed set of channels: online HMMs with
    K in ks, plus (windows=True) the window family."""

    def __init__(self, chans, A, seed, ks=KS, windows=False):
        self.chans = list(chans)
        self.hs = [PackedHMM(len(self.chans), A, K=k, seed=seed + 7 * k) for k in ks]
        if windows:
            self.hs.append(Window(len(self.chans), A))
        self.logw = np.zeros(len(self.hs))
        self.started = False
        self._prior = None

    def start(self, x):
        xs = np.asarray(x, float)[self.chans]
        for h in self.hs:
            h.observe(xs)
        self.started = True

    def predict(self, x, a, read=True):
        if not self.started:
            self.start(x)
        heads = [((p := h.marg(a)), p) if isinstance(h, Window) else h.forward(a, read) for h in self.hs]
        self._prior = [p for p, _ in heads]
        if read:
            w = np.exp(self.logw - self.logw.max())
            w /= w.sum()
            return sum(wk * q for wk, (_, q) in zip(w, heads))

    @staticmethod
    def _lp(p, h, ys):
        if isinstance(h, Window):
            q = np.clip(p, 1e-6, 1.0 - 1e-6)
            return float(np.sum(np.where(ys > 0.5, np.log(q), np.log(1.0 - q))))
        return np.log(max(1e-300, float(p @ h._lik(ys, h.E()))))

    def peek(self, x, a):
        """Predictive marginals for the step after a hypothetical next observation x (not
        learned): every family member conditions on x_g, the weights too."""
        xs = np.asarray(x, float)[self.chans]
        lw, preds = [], []
        for wk, h in zip(self.logw, self.hs):
            if isinstance(h, Window):
                p = h.marg(a)
                q = np.clip(p, 1e-6, 1.0 - 1e-6)
                lw.append(wk + float(np.sum(np.where(xs > 0.5, np.log(q), np.log(1.0 - q)))))
                saved = h.hist
                h.hist = (h.hist + [tuple(xs > 0.5)])[-h.WIN :]
                preds.append(h.marg(a))
                h.hist = saved
            else:
                prior = h.b @ h.T(a)
                post = prior * h._lik(xs, h.E())
                z = post.sum()
                lw.append(wk + np.log(max(z, 1e-300)))
                preds.append((post / max(z, 1e-300)) @ h.T(a) @ h.E())
        lw = np.asarray(lw)
        w = np.exp(lw - lw.max())
        w /= w.sum()
        return sum(wk * p for wk, p in zip(w, preds))

    def learn(self, a, y):
        """Return prequential joint evidence; the candidate updates share the same rules."""
        ys = np.asarray(y, float)[self.chans]
        lp = np.empty(len(self.hs))
        for i, (p, h) in enumerate(zip(self._prior, self.hs)):
            if isinstance(h, Window):
                lp[i] = self._lp(p, h, ys)
                h.update(a, ys)
            else:
                lp[i] = h.score_learn(a, ys, p)
        w = self.logw - self.logw.max()
        mix = np.log(np.exp(w).sum())
        out = float(np.log(np.exp(w + lp).sum()) - mix)
        self.logw = self.logw + lp
        self.logw -= self.logw.max()
        return out


class Decomposer:
    def __init__(self, n, A, v, seed=0, windows=False):
        self.n, self.A, self.seed, self.win = n, A, seed, windows
        self.chans = [i for i in range(n) if i != v]
        self.groups = [GroupModel([c], A, seed + 13 * c, ks=(2, 3), windows=windows) for c in self.chans]
        self.cand = []  # dicts: g1, g2 (channel tuples), merged, sep1, sep2, d, t
        self.t = 0
        m = len(self.chans)
        self.discovery = NeighborBank(m, 2 * GROUP_WIDTH, seed + 113, False)
        shape = (LAGS + 1, m, self.discovery.width)
        self.pair_s = np.zeros((4, *shape))  # binary n, source sum, target sum, cross
        self.proposal_count = 0
        self.tested_evidence = {}
        self.hist = []
        self.merges = []  # (t, channels) log

    def predict(self, x, a):
        # A group's gather must not convert a full-width Python sequence.
        x = np.asarray(x, dtype=float)
        out = np.full(self.n, 0.5)
        for g in self.groups:
            out[g.chans] = g.predict(x, a)
        for c in self.cand:
            for k in ("merged", "sep1", "sep2"):
                c[k].predict(x, a, read=False)
        return out

    def learn(self, x, a, y):
        y = np.asarray(y, dtype=float)
        self.t += 1
        scores = {tuple(g.chans): g.learn(a, y) for g in self.groups}
        done = []
        for c in self.cand:
            jm = c["merged"].learn(a, y)
            js = c["sep1"].learn(a, y) + c["sep2"].learn(a, y)
            c["joint"] += jm
            c["fresh"] += js
            c["warm"] += scores[c["g1"]] + scores[c["g2"]]
            c["d"] = c["joint"] - np.logaddexp(c["fresh"], c["warm"]) + np.log(2.0)
            if abs(c["d"]) > c["bar"]:
                done.append(c)
        for c in done:
            self.cand.remove(c)
            self._decide(c)
        self._stats(y)
        if not self.discovery.complete and self.t % len(self.chans) == 0:
            rr, cc = self.discovery.rotate()
            self.pair_s[:, :, rr, cc] = 0.0
        # Propose on a fixed cadence, but score each live comparison every step.
        if self.t % (LAGS + 1) == 0:
            self._propose(y)

    def _stats(self, y):
        z = np.asarray(y, float)[self.chans]
        if self.discovery.width:
            src = self.discovery.source
            yy = (z > 0.5)[:, None]
            samples = [z, *reversed(self.hist)]
            xx = (np.asarray(samples) > 0.5)[:, src]
            n = len(samples)
            self.pair_s[0, :n] += 1.0
            self.pair_s[1, :n] += xx
            self.pair_s[2, :n] += yy
            self.pair_s[3, :n] += xx * yy
        self.hist = (self.hist + [z])[-LAGS:]

    def _sparse_pairs(self, busy):
        owners = {ch: g for g in self.groups for ch in g.chans}
        order = {g: i for i, g in enumerate(self.groups)}
        groups = {g: tuple(g.chans) for g in self.groups}
        scores = binary_dependency_scores(self.pair_s)
        # One null vs degree × lags possible parent choices per target.
        code = np.log(max(1, self.discovery.width * (LAGS + 1)))
        valid = {g for g in self.groups if not busy.intersection(g.chans)}
        best = {}
        for j, sources in enumerate(self.discovery.source):
            dest = owners[self.chans[j]]
            if dest not in valid:
                continue
            for i, p in enumerate(sources):
                orig = owners[self.chans[p]]
                if orig is dest or orig not in valid or len(orig.chans) + len(dest.chans) > GROUP_WIDTH:
                    continue
                left, right = (orig, dest) if order[orig] < order[dest] else (dest, orig)
                key = groups[left], groups[right]
                prior = self.tested_evidence.get(key, 0.0)
                score = scores[j, i]
                if score > code + prior:
                    best[key] = max(best.get(key, -np.inf), score)
        return best

    def _propose(self, y):
        if len(self.cand) >= M:
            return
        busy = {ch for c in self.cand for ch in c["g1"] + c["g2"]}
        options = self._sparse_pairs(busy)
        # M is fixed. Linear selection beats sorting all sparse proposals.
        while options and len(self.cand) < M:
            g1, g2 = max(options, key=lambda k: (options[k], k))
            proposal_score = options[(g1, g2)]
            options = {k: s for k, s in options.items() if not set(g1 + g2).intersection(k[0] + k[1])}
            sd = self.seed + 1000 + self.t
            c = dict(
                g1=g1,
                g2=g2,
                t=self.t,
                d=0.0,
                merged=GroupModel(sorted(g1 + g2), self.A, sd, windows=self.win),
                sep1=GroupModel(g1, self.A, sd + 1, ks=self._ks(g1), windows=self.win),
                sep2=GroupModel(g2, self.A, sd + 2, ks=self._ks(g2), windows=self.win),
            )
            for k in ("merged", "sep1", "sep2"):
                c[k].start(y)  # belief from the latest observation
            self.proposal_count += 1
            # Structural prior charges locating the edge and its latent
            # dimension. Repeated looks get a summable prior over trials.
            k = self.proposal_count
            edge = np.log1p(self.discovery.width * (LAGS + 1))
            bar = edge + np.log(k) + np.log1p(k) + np.log(len(KS))
            c.update(bar=bar, joint=0.0, fresh=0.0, warm=0.0, tested=proposal_score)
            self.cand.append(c)

    @staticmethod
    def _ks(g):
        return (2, 3) if len(g) == 1 else KS

    def _decide(self, c):
        G = [tuple(g.chans) for g in self.groups]
        if c["g1"] not in G or c["g2"] not in G:
            return
        if c["d"] > c["bar"]:
            self.groups = [g for g in self.groups if tuple(g.chans) not in (c["g1"], c["g2"])]
            self.groups.append(c["merged"])
            self.merges.append((self.t, tuple(sorted(c["g1"] + c["g2"])), "slow"))
        else:
            key = c["g1"], c["g2"]
            if len(self.tested_evidence) >= max(1, len(self.chans) * self.discovery.width):
                self.tested_evidence.pop(next(iter(self.tested_evidence)))
            self.tested_evidence[key] = c["tested"]

    def peek(self, x, a, ch):
        """Probe: P(channel ch on at the step after a hypothetical observation x)."""
        g = next(g for g in self.groups if ch in g.chans)
        return float(g.peek(x, a)[g.chans.index(ch)])

    def peek_all(self, x, a):
        """Predictive marginals of every channel after a hypothetical observation x (not
        learned); the value channel stays .5."""
        x = np.asarray(x, dtype=float)
        out = np.full(self.n, 0.5)
        for g in self.groups:
            if g.started:
                out[g.chans] = g.peek(x, a)
        return out

    def partition(self):
        return sorted(tuple(g.chans) for g in self.groups)
