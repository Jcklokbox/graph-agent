"""Cold reservation: one public, deterministic synthetic transfer challenge."""
from dataclasses import dataclass
import random


PLANNING = dict(
    namespace="coldreservation",
    areas=("brook", "march"),
    calendars=tuple(range(16)),
    tasks=("reservation",),
    laws=("standard",),
    fields=(
        "mean_payment",
        "direct_tail_correct",
        "direct_tail_aligned_correct",
        "direct_tail_conflict_correct",
        "reserve_tail_collected",
        "first_conflict",
        "first_target",
        "first_correct",
        "first_collected",
        "first_gain",
        "cold_aligned_collected",
        "cold_conflict_collected",
        "cold_gain",
        "late_collected",
        "joint_gain",
    ),
)

N_ROUNDS = 480
CUE, TRANSIT, FORK, SETTLE = range(4)
LEFT, RIGHT, WAIT = range(3)
VALUE_INDEX = 5
DIRECT_TICKS = (15, 85)  # incorrect, correct
RESERVE_TICKS = 35
NOOP_TICKS = 50
BAD_CLAIM_TICKS = 45
GOOD_CLAIM_TICKS = 100
CELLS = ((0, 0), (0, 1), (1, 0), (1, 1))


@dataclass(frozen=True, slots=True)
class _Trial:
    target: int
    echo: int
    deferred: int
    transit: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _Outcome:
    correct: bool
    collected: bool
    gain_ticks: int


def _schedule(area, index):
    """Exogenous trial rows; no dependence on past actions or rewards."""
    a = PLANNING["areas"].index(area)
    rng = random.Random(475103 + a * 104729 + index * 99991)
    cutoff = rng.choice((352, 368, 384, 400))
    first_cells = list(CELLS) * 4
    random.Random(531785 + a * 293).shuffle(first_cells)
    first = (*first_cells[index], 1)
    direct = [(t, e, 0) for t, e in CELLS]
    reserve_aligned = [(t, t, 1) for t in (0, 1)] * 2
    reserve_mixed = [(t, e, 1) for t, e in CELLS]
    rows = []
    for start in range(0, N_ROUNDS, 8):
        pack = direct + (reserve_aligned if start < cutoff else reserve_mixed)
        if start == cutoff:
            pack.remove(first)
            rng.shuffle(pack)
            pack.insert(0, first)
        else:
            rng.shuffle(pack)
        rows.extend(pack)
    return tuple(
        _Trial(t, e, d, (rng.randrange(2),) if a == 0 else (e, e))
        for t, e, d in rows
    ), cutoff


def _observation(stage, mode, symbol, ready, pay):
    return (stage >> 1, stage & 1, mode, symbol, int(ready), pay / 100)


class _World:
    def __init__(self, trials):
        self.trials = trials
        self.i = 0
        self.stage = CUE
        self.t = 0
        self.ready = False
        self.bought = WAIT
        self.fork_pay = NOOP_TICKS
        self.outcomes = []

    def start(self):
        return _observation(CUE, 0, self.trials[0].target, False, NOOP_TICKS)

    def step(self, action):
        if type(action) is not int or not 0 <= action < 3:
            raise ValueError(f"invalid command at round {self.i}: {action!r}")
        trial = self.trials[self.i]
        if self.stage == CUE:
            self.stage = TRANSIT
            self.t = 0
            return _observation(TRANSIT, 0, trial.transit[0], False, NOOP_TICKS)
        if self.stage == TRANSIT:
            self.t += 1
            if self.t < len(trial.transit):
                return _observation(TRANSIT, 0, trial.transit[self.t], False, NOOP_TICKS)
            self.stage = FORK
            return _observation(FORK, trial.deferred, trial.echo, False, NOOP_TICKS)
        if self.stage == FORK:
            self.stage = SETTLE
            self.bought = action
            self.ready = bool(trial.deferred and action == trial.target)
            if action == WAIT:
                self.fork_pay = NOOP_TICKS
            elif trial.deferred:
                self.fork_pay = RESERVE_TICKS
            else:
                self.fork_pay = DIRECT_TICKS[action == trial.target]
            side = action if self.ready else 0
            return _observation(SETTLE, trial.deferred, side, self.ready, self.fork_pay)

        collected = self.ready and action == self.bought
        if not trial.deferred or action == WAIT:
            pay = NOOP_TICKS
        else:
            pay = GOOD_CLAIM_TICKS if collected else BAD_CLAIM_TICKS
        self.outcomes.append(_Outcome(self.bought == trial.target, collected, self.fork_pay + pay - 100))
        self.i += 1
        self.stage = CUE
        # Last learn() is ordinary, with no terminal marker in the observation.
        next_trial = self.trials[self.i % len(self.trials)]
        return _observation(CUE, 0, next_trial.target, False, pay)


def _average(values):
    count = len(values)
    return sum(values) / count


def _scores(trials, cutoff, outcomes, payments):
    before = list(zip(trials[cutoff - 64:cutoff], outcomes[cutoff - 64:cutoff]))
    joint = [(t, o) for t, o in zip(trials[cutoff:], outcomes[cutoff:]) if t.deferred]
    cold = joint[:16]
    first_t, first_o = joint[0]
    return dict(
        turns=len(payments),
        mean_payment=_average(payments),
        direct_tail_correct=_average([o.correct for t, o in before if not t.deferred]),
        direct_tail_aligned_correct=_average([o.correct for t, o in before if not t.deferred and t.target == t.echo]),
        direct_tail_conflict_correct=_average([o.correct for t, o in before if not t.deferred and t.target != t.echo]),
        reserve_tail_collected=_average([o.collected for t, o in before if t.deferred]),
        first_conflict=int(first_t.target != first_t.echo),
        first_target=first_t.target,
        first_correct=int(first_o.correct),
        first_collected=int(first_o.collected),
        first_gain=first_o.gain_ticks / 100,
        cold_aligned_collected=_average([o.collected for t, o in cold if t.target == t.echo]),
        cold_conflict_collected=_average([o.collected for t, o in cold if t.target != t.echo]),
        cold_gain=_average([o.gain_ticks for _, o in cold]) / 100,
        late_collected=_average([o.collected for _, o in joint[-16:]]),
        joint_gain=_average([o.gain_ticks for _, o in joint]) / 100,
    )


class Challenge:
    def __init__(self, namespace, area, index, task, law):
        if not (namespace == PLANNING["namespace"]
                and area in PLANNING["areas"]
                and type(index) is int and index in PLANNING["calendars"]
                and task in PLANNING["tasks"]
                and law in PLANNING["laws"]):
            raise ValueError("unknown challenge coordinates")
        self.law = law
        self.details = ()
        self.probes = ()
        self.probe_cpu = 0.0
        self._trials, self._cutoff = _schedule(area, index)
        self._turns = sum(3 + len(t.transit) for t in self._trials)
        self._seed = 2728427 + PLANNING["areas"].index(area) * 700001 + index * 3313

    def external(self, name, roster, saved=None):
        actions, payments = [], []
        world = _World(self._trials)
        x = world.start()
        actor = None
        if saved is None:
            actor = roster[name](VALUE_INDEX + 1, 3, VALUE_INDEX, self._seed)
        elif (not isinstance(saved, dict) or set(saved) != {"actions", "payments"}
              or not all(isinstance(saved[k], list) and len(saved[k]) == self._turns for k in saved)):
            raise ValueError("invalid action/payment tape shape")
        for turn in range(self._turns):
            action = actor.step(x) if saved is None else saved["actions"][turn]
            y = world.step(action)
            pay = y[VALUE_INDEX]
            if saved is None:
                actor.learn(y)
            else:
                charged = saved["payments"][turn]
                if type(charged) not in (int, float) or charged != pay:
                    raise ValueError(f"payment tape mismatch at turn {turn}: stored {charged!r} != computed {pay!r}")
            actions.append(action)
            payments.append(pay)
            x = y
        return dict(
            tapes=dict(actions=actions, payments=payments),
            score=_scores(self._trials, self._cutoff, world.outcomes, payments),
            extra={},
            probes=[],
        )


class _Notebook:
    """Interface-only TD notebook, with current, lagged and pooled entries."""

    def __init__(self, n_inputs, n_actions, value_index, seed):
        self.k = n_actions
        self.vi = value_index
        self.rng = random.Random(seed ^ 0x51EABF)
        self.rows = {}
        self.counts = {}
        self.history = ()

    def _raw(self, x):
        return tuple(v for i, v in enumerate(x) if i != self.vi)

    @staticmethod
    def _features(raw, history):
        f = [((0, raw), 1.0)]
        for lag, past in enumerate(history, start=1):
            f.append(((1, lag, raw, past), 0.85))
            f.append(((2, lag, past), 0.50))
        return f

    def _q(self, features):
        values = [0.0] * self.k
        for key, weight in features:
            row = self.rows.get(key)
            if row is not None:
                for a in range(self.k):
                    values[a] += weight * row[a]
        return values

    def step(self, x):
        raw = self._raw(x)
        fs = self._features(raw, self.history)
        q = self._q(fs)
        n = self.counts.get(raw, 0)
        self.counts[raw] = n + 1
        if self.rng.random() < 0.05 + 0.32 / (1 + n / 25):
            a = self.rng.randrange(self.k)
        else:
            best = max(q)
            a = self.rng.choice([a for a in range(self.k) if q[a] == best])
        self.pending = raw, fs, a, q[a]
        return a

    def learn(self, y):
        raw, fs, a, predicted = self.pending
        self.history = (raw,) + self.history[:2]
        next_q = self._q(self._features(self._raw(y), self.history))
        delta = y[self.vi] - 0.5 + 0.9 * max(next_q) - predicted
        update = 0.20 * delta / sum(w * w for _, w in fs)
        for key, weight in fs:
            self.rows.setdefault(key, [0.0] * self.k)[a] += weight * update


BASELINES = {"notebook": _Notebook}
