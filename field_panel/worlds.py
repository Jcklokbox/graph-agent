"""Panel 1.0: the agent sees four numbers and only its chosen payoff.

Each generator sends one frame with evaluator-only scoring metadata.
It receives the actual action, never a forecast or internal state.
"""

from dataclasses import dataclass
from hashlib import sha256
from random import Random

BUNDLES, HORIZON = 12, 128
TASKS = ("noise", "swap", "silent", "cue", "gap", "route", "resource")
FAIR = ("noise", "cue", "gap", "route")
CUT = {"noise": 64, "cue": 80, "gap": 80, "route": 80, "resource": 64}


def seed(cohort, number, task, stream):
    tag = f"field-1.0|{cohort}|{number}|{task}|{stream}"
    return int.from_bytes(sha256(tag.encode()).digest()[:8], "big")


@dataclass(frozen=True)
class Stop:
    frame: tuple[int, ...]
    rates: tuple[float, float] = (0.5, 0.5)
    preferred: int | None = None
    response: int | None = None


def pays(action, high, low):
    return (high, low) if action == 0 else (low, high)


class Tape:
    def __init__(self, cohort, number, task):
        if task not in TASKS:
            raise ValueError(task)
        self.task = task

        def draw(tag):
            return Random(seed(cohort, number, task, tag))

        self.actor_seed = seed(cohort, number, task, "agent") & 0xFFFFFFFF
        code = draw("code")
        self.order = code.sample(range(3), 3)
        self.mask = code.choices((0, 1), k=3)
        self.a = code.randrange(2)
        self.cut = CUT.get(task, draw("turn").randint(52, 76))
        self.bits = draw("signal").choices((0, 1), k=HORIZON)
        self.other = draw("null").choices((0, 1), k=HORIZON)
        self.distractors = draw("nuisance").choices(((0, 0), (0, 1), (1, 0)), k=HORIZON)
        coins = draw("coins")
        self.coins = tuple(coins.random() for _ in range(HORIZON))

    def encode(self, *bits):
        return tuple(v ^ bits[j] for v, j in zip(self.mask, self.order))

    def stream(self, branch):
        if branch not in self.branches:
            raise ValueError(branch)
        q, a, frame = self.task, self.a, self.encode
        null = branch == "null"
        if q in ("noise", "swap", "silent", "cue"):
            for t in range(HORIZON):
                after = t >= self.cut
                target, rates = a, pays(a, 0.85, 0.15)
                x = frame(0, 0, 0)
                if q == "noise":
                    if after and branch != "static":
                        x = frame(self.bits[t], 0, 0)
                    if null and after:
                        target = self.other[t]
                        rates = pays(target, 0.85, 0.15)
                if q == "cue":
                    x = frame(self.bits[t], *((1, 1) if after else self.distractors[t]))
                    target = self.other[t] if null and after else self.bits[t] ^ a
                    rates = pays(target, 0.85, 0.15)
                if q == "swap":
                    target = a ^ int(after and not null)
                    rates = pays(target, 0.80, 0.20)
                if q == "silent":
                    improved = after and not null
                    target = a ^ int(improved)
                    rates = pays(a, 0.65, 0.95 if improved else 0.35)
                response = 1 - a if q in ("swap", "silent") else target
                yield Stop(x, rates, target, response)
            return
        if q in ("route", "gap"):
            for j in range(56):
                after = j >= 40
                hidden = null and after
                if q == "gap":
                    yield Stop(frame(0, 0, self.bits[j]))
                    if after:
                        yield Stop(frame(0, 1, 1))
                    target = self.other[j] if hidden else self.bits[j] ^ a
                    yield Stop(frame(1, 0, 0), pays(target, 0.85, 0.15), target, target)
                else:
                    target = self.other[j] if hidden else a
                    chosen = yield Stop(frame(0, 0, 0), preferred=target, response=target)
                    if after:
                        yield Stop(frame(0, 1, 1))
                    rich = int(chosen == target)
                    p = 0.85 if rich else 0.15
                    yield Stop(frame(1, 0, rich), (p, p))
            return
        last = 1 - a
        for j in range(96):
            if j >= 64:
                yield Stop(frame(0, 1, 0))
            playback = null and j >= 64
            p = 0.70 if playback else 0.95 if last != a else 0.45
            target = a if playback else 1 - last
            last = yield Stop(frame(0, 0, 0), pays(a, p, 0.25), target, 1 - last)

    @property
    def branches(self):
        return ("live", "null", "static") if self.task == "noise" else ("live", "null")


def play(tape, branch, actor, key):
    stream = tape.stream(branch)
    current = next(stream)
    x = (*current.frame, 0.5)
    actions, rewards, acquired, tested, response = [], [], [], [], []
    expected = 0.0
    split = compared = 0
    for t, coin in enumerate(tape.coins):
        action = actor.step(x)
        if action not in (0, 1):
            raise ValueError("Expected one of two actions")
        action = int(action)
        if key == "main":
            plan = actor.last_decision.plan
            split += plan.projection == "action split"
            compared += plan.split_log_evidence is not None
        if current.preferred is not None:
            correct = int(action == current.preferred)
            if t < tape.cut:
                acquired.append(correct)
            else:
                tested.append(correct)
                response.append(int(action == current.response))
        p = current.rates[action]
        expected += p
        won = int(coin < p)
        actions.append(str(action))
        rewards.append(str(won))
        nxt = stream.send(action) if t + 1 < HORIZON else None
        if nxt is None:
            try:
                stream.send(action)
            except StopIteration:
                pass
            else:
                raise AssertionError("Unexpected extra step")
        x = (*(nxt or current).frame, won)
        actor.learn(x)
        current = nxt
    if len(acquired) < 16 or len(tested) < 16:
        raise AssertionError("Insufficient opportunities")
    return {
        "task": tape.task,
        "branch": branch,
        "cut": tape.cut,
        "actions": "".join(actions),
        "rewards": "".join(rewards),
        "expected": expected,
        "before": sum(acquired[-16:]),
        "hit": sum(tested),
        "respond": sum(response),
        "total": len(tested),
        "first": tested[0],
        "split": split,
        "compared": compared,
    }


def bundle(cohort, number, key, factory):
    rows = []
    for task in TASKS:
        tape = Tape(cohort, number, task)
        group = [play(tape, k, factory(tape.actor_seed), key) for k in tape.branches]
        for r in group[1:]:
            for field in ("actions", "rewards"):
                if group[0][field][: tape.cut] != r[field][: tape.cut]:
                    raise AssertionError(f"Different {field} before exposure: {task}")
        rows.extend(group)
    return rows
