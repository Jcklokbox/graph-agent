"""Dense correlation, fast and conjunctive predictor experiments, never used by Agent."""

from __future__ import annotations

import numpy as np
from graph_agent.sensory.decompose import KS, LAGS, GroupModel, M, Window

W, MIN_AGE, LOG_BF, REJECT, COOL = 500, 200, 3.0, 10.0, 1500
C_FAST = 9.0  # fast test: merge when the pairwise log BF exceeds this (D-9)
OWN = 3  # fast test (null 'own'): j's own last OWN values form the key
QBINS = 8  # fast test (null 'resid', D-10): bins of j's current group predictive
C_CONJ, CONJ_AGE, CONJ_COOL, CONJ_PEN = 2, 2000, 1000, np.log(4.0)  # conjunctive candidates (D-13)
CONJ_REJECT = 10.0  # drop a candidate early only on strong evidence against it


class Conj:
    """Conjunctive explanation of one channel j (D-13): j is emitted by the JOINT hidden state
    of its own group and of one other group (factorial HMM with a shared emission, as
    `World.links`). Prediction  sum_{s,u} b_own'(s) b_other'(u) E[s, u]  with the predicted
    beliefs of the two groups' most probable HMMs (mean-field: the two beliefs are taken as
    independent) and Beta(.5, .5) counts E filled with the posterior responsibilities.
    `adv` = log P(j's data | conj) - log P(j's data | group model) since creation: the log Bayes
    factor of the conjunctive parent set against the group alone."""

    def __init__(self, j, own, other, t):
        self.j, self.own, self.other, self.t0 = j, own, other, t
        self.ho, self.hg = self._best(own), self._best(other)
        self.n1 = np.zeros((self.ho.K, self.hg.K))
        self.n = np.zeros((self.ho.K, self.hg.K))
        self.adv, self.p = 0.0, 0.5

    @staticmethod
    def _best(g):
        idx = [i for i, h in enumerate(g.hs) if not isinstance(h, Window)]
        return g.hs[max(idx, key=lambda i: g.logw[i])]

    def predict(self, a):
        if self.ho.b is None or self.hg.b is None:
            self.bo = self.bg = None
            self.p = 0.5
            return self.p
        self.bo, self.bg = self.ho.b @ self.ho.T(a), self.hg.b @ self.hg.T(a)
        self.E = (self.n1 + 0.5) / (self.n + 1.0)
        self.p = float(self.bo @ self.E @ self.bg)
        return self.p

    def learn(self, yj, p_base):
        p = min(1.0 - 1e-6, max(1e-6, self.p))
        q = min(1.0 - 1e-6, max(1e-6, p_base))
        self.adv += (np.log(p) - np.log(q)) if yj else (np.log(1.0 - p) - np.log(1.0 - q))
        if self.bo is None:
            return
        r = np.outer(self.bo, self.bg) * (self.E if yj else 1.0 - self.E)
        r /= r.sum()
        self.n += r
        if yj:
            self.n1 += r


class DenseDecomposer:
    def __init__(self, n, A, v, seed=0, windows=False, fast=False, conj=False):
        """conj: add conjunctive candidates per channel (D-13). fast: False | True (null key = j's own last OWN values, D-9) | "resid" (null key =
        bin of j's current group predictive, D-10)."""
        self.n, self.A, self.seed, self.win, self.fast = n, A, seed, windows, fast
        self.lastp = None
        self.conj = conj
        self.cj = {}  # channel -> list of Conj
        self.cj_cool = {}  # (channel, other group) -> step until which not retried
        self.chans = [i for i in range(n) if i != v]
        self.groups = [GroupModel([c], A, seed + 13 * c, ks=(2, 3), windows=windows) for c in self.chans]
        self.cand = []  # dicts: g1, g2 (channel tuples), merged, sep1, sep2, d, t
        self.cool = {}
        self.t = 0
        m = len(self.chans)
        self.s1 = np.zeros(m)
        self.s11 = np.zeros((LAGS + 1, m, m))
        self.cnt = 0
        self.hist = []
        self.merges = []  # (t, channels) log
        if fast:  # D-9: exact pairwise sequential evidence
            L = LAGS + 1
            K0 = QBINS if fast == "resid" else 2**OWN
            self.f1 = np.zeros((m, m, L, K0, 2, 2))  # i, j, lag, own key of j, x_i(t+1-lag), x_j(t+1)
            self.f0 = np.zeros((m, K0, 2))  # j, own key of j, x_j(t+1)
            self.own = np.zeros(m, int)  # j's last OWN values as an integer
            self.ll1 = np.zeros((m, m, L))
            self.ll0 = np.zeros(m)
            self.fh = []  # last LAGS observations (channel order)

    # ------------------------------------------------------------------ interface
    def predict(self, x, a):
        # A group's gather must not convert a full-width Python sequence.
        x = np.asarray(x, dtype=float)
        out = np.full(self.n, 0.5)
        for g in self.groups:
            out[g.chans] = g.predict(x, a)
        for c in self.cand:
            for k in ("merged", "sep1", "sep2"):
                c[k].predict(x, a, read=False)
        self.base = out.copy()
        if self.conj:
            for j, lst in self.cj.items():
                if lst:
                    lw = np.array([0.0] + [c.adv - CONJ_PEN for c in lst])
                    w = np.exp(lw - lw.max())
                    w /= w.sum()
                    out[j] = w[0] * out[j] + sum(wk * c.predict(a) for wk, c in zip(w[1:], lst))
        self.lastp = out
        return out

    def learn(self, x, a, y):
        y = np.asarray(y, dtype=float)
        self.t += 1
        for g in self.groups:
            g.learn(a, y)
        done = []
        for c in self.cand:
            jm = c["merged"].learn(a, y)
            js = c["sep1"].learn(a, y) + c["sep2"].learn(a, y)
            c["d"] += jm - js
            age = self.t - c["t"]
            if age >= W or (age >= MIN_AGE and c["d"] < -REJECT):
                done.append(c)
        for c in done:
            self.cand.remove(c)
            self._decide(c)
        if self.conj:
            yb = np.asarray(y, float) > 0.5
            for j, lst in self.cj.items():
                for c in lst:
                    c.learn(bool(yb[j]), self.base[j])
        self._stats(y)
        if self.conj and self.t % 50 == 0 and self.t >= 200:
            self._conj_manage()
        if self.fast:
            self._fast(x, y)
        if self.t % 50 == 0 and self.t >= 200:
            self._propose(y)

    # ------------------------------------------------------------------ structure
    def _stats(self, y):
        z = np.asarray(y, float)[self.chans]
        self.s1 += z
        self.s11[0] += np.outer(z, z)
        for lag, past in enumerate(reversed(self.hist), 1):
            self.s11[lag] += np.outer(past, z)
        self.hist = (self.hist + [z])[-LAGS:]
        self.cnt += 1

    def _fast(self, x, y):
        """Update the pairwise KT evidence with the transition x -> y and merge the groups of
        any pair whose log Bayes factor exceeds C_FAST."""
        prev = (np.asarray(x, float)[self.chans] > 0.5).astype(int)
        nxt = (np.asarray(y, float)[self.chans] > 0.5).astype(int)
        m, L = len(self.chans), LAGS + 1
        # source values per lag: lag 0 = x_i(t+1), lag l = x_i(t+1-l)
        hist = [nxt, prev] + self.fh[::-1]
        src = np.array([hist[l] if l < len(hist) else np.zeros(m, int) for l in range(L)])
        ok = np.array([l < len(hist) for l in range(L)])
        J = np.arange(m)
        if self.fast == "resid":
            q = np.asarray(self.lastp, float)[self.chans]
            own = np.minimum((q * QBINS).astype(int), QBINS - 1)
        else:
            own = self.own = ((self.own << 1) | prev) & (2**OWN - 1)
        c0 = self.f0[J, own]  # (m, 2)
        p0 = (c0[J, nxt] + 0.5) / (c0.sum(1) + 1.0)
        self.ll0 += np.log(p0)
        self.f0[J, own, nxt] += 1.0
        I, Jm, Lg = np.meshgrid(np.arange(m), J, np.arange(L), indexing="ij")
        xs = src[Lg, I]  # x_i at lag
        cell = self.f1[I, Jm, Lg, own[Jm], xs]  # (m, m, L, 2)
        p1 = (np.take_along_axis(cell, nxt[Jm][..., None], -1)[..., 0] + 0.5) / (cell.sum(-1) + 1.0)
        self.ll1 += np.where(ok[None, None, :], np.log(p1), np.log(p0)[None, :, None])
        np.add.at(
            self.f1,
            (I, Jm, Lg, own[Jm], xs, nxt[Jm]),
            ok[None, None, :].astype(float) * np.ones_like(I, float),
        )
        self.fh = (self.fh + [prev])[-LAGS:]
        if self.t < 10:
            return
        a = self.ll1 - self.ll1.max(-1, keepdims=True)
        bf = self.ll1.max(-1) + np.log(np.exp(a).mean(-1)) - self.ll0[None, :]
        np.fill_diagonal(bf, -np.inf)
        while True:
            gid = {c: k for k, g in enumerate(self.groups) for c in g.chans}
            ch = self.chans
            best, pair = C_FAST, None
            for i, j in zip(*np.nonzero(bf > C_FAST)):
                if gid[ch[i]] != gid[ch[j]] and bf[i, j] > best:
                    best, pair = bf[i, j], (gid[ch[i]], gid[ch[j]])
            if pair is None:
                return
            g1, g2 = self.groups[pair[0]], self.groups[pair[1]]
            merged = GroupModel(
                sorted(g1.chans + g2.chans), self.A, self.seed + 5000 + self.t, windows=self.win
            )
            merged.start(y)
            self.groups = [g for g in self.groups if g is not g1 and g is not g2] + [merged]
            self.merges.append((self.t, tuple(merged.chans), "fast"))
            self.cand = [c for c in self.cand if not (set(c["g1"] + c["g2"]) & set(merged.chans))]

    def _corr(self):
        n = self.cnt
        mu = self.s1 / n
        var = np.maximum(mu * (1.0 - mu), 1e-6)
        sd = np.sqrt(var)
        S = np.outer(sd, sd)
        best = np.abs(self.s11[0] / n - np.outer(mu, mu)) / S
        for lag in range(1, LAGS + 1):
            c = np.abs(self.s11[lag] / max(1, n - lag) - np.outer(mu, mu)) / S
            best = np.maximum(best, np.maximum(c, c.T))
        return best

    def _propose(self, y):
        if len(self.cand) >= M:
            return
        busy = {ch for c in self.cand for ch in c["g1"] + c["g2"]}
        C = self._corr()
        idx = {c: i for i, c in enumerate(self.chans)}
        G = [tuple(g.chans) for g in self.groups]
        options = {}
        for i, g1 in enumerate(G):
            for g2 in G[i + 1 :]:
                key = g1, g2
                if not busy.intersection(g1 + g2) and self.cool.get(key, -1) <= self.t:
                    options[key] = max(C[idx[a], idx[b]] for a in g1 for b in g2)
        while options and len(self.cand) < M:
            g1, g2 = max(options, key=lambda k: (options[k], k))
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
            self.cand.append(c)
            busy |= set(g1) | set(g2)

    def _conj_manage(self):
        """Per channel keep at most C_CONJ conjunctive candidates: drop those whose groups
        were merged away, whose evidence falls below -CONJ_REJECT, or that still lose to the
        group model after CONJ_AGE steps; refill with the
        other groups in order of their largest |correlation| with j (XOR-like links have none,
        so the order only ranks — every group is tried in turn, a dropped pair waits
        CONJ_COOL steps)."""
        C = self._corr()
        idx = {c: i for i, c in enumerate(self.chans)}
        gof = {c: g for g in self.groups for c in g.chans}
        for j in self.chans:
            own = gof[j]
            keep = []
            for c in self.cj.get(j, []):
                alive = c.own is own and any(c.other is g for g in self.groups)
                if not alive:
                    continue  # structure changed: no evidence against the pair
                if c.adv > -CONJ_REJECT and not (self.t - c.t0 >= CONJ_AGE and c.adv < 0.0):
                    keep.append(c)
                else:
                    self.cj_cool[(j, tuple(c.other.chans))] = self.t + CONJ_COOL
            used = {tuple(c.other.chans) for c in keep}
            others = [
                g
                for g in self.groups
                if g is not own
                and tuple(g.chans) not in used
                and self.cj_cool.get((j, tuple(g.chans)), -1) <= self.t
                and g.started
            ]
            others.sort(key=lambda g: -max(C[idx[j], idx[c]] for c in g.chans))
            for g in others[: C_CONJ - len(keep)]:
                keep.append(Conj(j, own, g, self.t))
            self.cj[j] = keep

    @staticmethod
    def _ks(g):
        return (2, 3) if len(g) == 1 else KS

    def _decide(self, c):
        G = [tuple(g.chans) for g in self.groups]
        if c["g1"] not in G or c["g2"] not in G:
            return
        if c["d"] > c.get("bar", LOG_BF):
            self.groups = [g for g in self.groups if tuple(g.chans) not in (c["g1"], c["g2"])]
            self.groups.append(c["merged"])
            self.merges.append((self.t, tuple(sorted(c["g1"] + c["g2"])), "slow"))
        else:
            key = c["g1"], c["g2"]
            self.cool[key] = self.t + COOL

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
