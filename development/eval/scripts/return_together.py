"""An unannounced improvement while an older event still matters.

From development/: python -m eval.scripts.return_together --example 0
"""

from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from random import Random
from statistics import mean

from eval.scripts.quiet_probe import paired
from eval.scripts.revision_blind import TRIALS, Informed, Tape
from eval.scripts.revision_probe import Direct, main
from research.draw_agent import DrawNow
from research.event_agent import EventAgent
from research.season_agent import SeasonAgent

N, START = 16, 2061000
WORLDS = ("steady", "better")
POLICIES = ("share", "off", "thompson", "informed", "season")


@dataclass(frozen=True)
class Result:
    tape: int
    policy: str
    world: str
    steps: int
    earned: int
    post: int
    post_earned: int
    direct: int
    first: int
    delayed: int
    early: int
    late: int


@dataclass
class State:
    agent: object
    x: tuple
    cue: object = None
    steps: int = 0
    earned: int = 0
    delayed: int = 0
    early: int = 0
    late: int = 0
    post: int = 0
    post_earned: int = 0
    direct: int = 0
    first: int = 0


def initial(p, tape):
    x = (*tape.rounds[0].frames[0], 0.5)
    if p == "informed":
        # Explicit roles, cue, and permission to pool all intervening decisions.
        return State(Direct(tape.seed, True), x, Informed(tape.seed))
    if p == "thompson":
        return State(Direct(tape.seed, True), x)
    if p == "sample":
        return State(DrawNow(3, tape.seed), x)
    if p == "share":
        return State(EventAgent(3, tape.seed, share=True), x)
    if p in ("off", "season"):
        return State(SeasonAgent(3, tape.seed, retention=0.98 if p == "season" else 0), x)
    raise ValueError(p)


def play(s, tape, times, best, *, post=False, alternative=0.35):
    records = []
    for t in times:
        r = tape.rounds[t]
        for j, frame in enumerate(r.frames):
            if s.x[:-1] != frame:
                raise AssertionError("Mismatched observation")
            delayed = j == len(r.frames) - 1
            if s.cue is None:
                u = s.agent.step(s.x)
            elif delayed:
                u = s.cue.choose(r.cue)
            else:
                u = 0 if j == 0 else s.agent.step((0, s.x[-1]))

            if delayed:
                hit = u == r.target
                prob = 0.85 if hit else 0.15
                s.delayed += hit
                s.early += hit * any(c <= t < c + 24 for c in tape.cuts)
                s.late += hit * any(c - 32 <= t < c for c in (*tape.cuts, TRIALS))
            elif j == 0:
                prob = 0.5
            else:
                prob = 0.65 if u == best else alternative
            y = int(r.coins[j] < prob)
            if post and j > 0 and not delayed:
                right = (u == best) != (alternative > 0.65)
                s.direct += right
                s.first += right * (s.post < 48)
                s.post += 1
                s.post_earned += y
            nxt = tape.rounds[t + 1].frames[0] if delayed else r.frames[j + 1]
            s.x = (*nxt, y)
            if s.cue is None:
                s.agent.learn(s.x)
            elif delayed:
                s.cue.update(r.cue, u, y)
            elif j > 0:
                s.agent.learn((0, y))
            s.steps += 1
            s.earned += y
            if post:
                records.append((u, y))
    return records


def pair(i, p, tape, *, better_rate=0.95, start=None):
    if not 0.65 < better_rate <= 1:
        raise ValueError("Improvement must make the alternative better than the incumbent")
    rng = Random(tape.seed + 281)
    change, best = rng.randint(136, 184), rng.randrange(2)
    if start is None:
        start = initial(p, tape)
    play(start, tape, range(change), best)
    rows = []
    traces = []
    for w in WORLDS:
        s = deepcopy(start)
        traces.append(
            play(
                s,
                tape,
                range(change, TRIALS),
                best,
                post=True,
                alternative=better_rate if w == "better" else 0.35,
            )
        )
        if hasattr(s.agent, "motion") and s.agent.motion.events != s.steps:
            raise AssertionError("Every decision requires one real outcome")
        rows.append(
            Result(
                i,
                p,
                w,
                s.steps,
                s.earned,
                s.post,
                s.post_earned,
                s.direct,
                s.first,
                s.delayed,
                s.early,
                s.late,
            )
        )
    for (u, y), (v, z) in zip(*traces, strict=True):
        if u != v:
            raise AssertionError("Different actions before different evidence")
        if y != z:
            if u == best or y > z:
                raise AssertionError("The change cannot be seen in this outcome")
            break
    return rows


def block(i):
    tape = Tape(i, start=START)
    return [r for p in POLICIES for r in pair(i, p, tape)]


def display(rows, *, policies=POLICIES):
    target = policies[-1]
    by_key = {(r.tape, r.policy, r.world): r for r in rows}
    keys = set(product(range(N), policies, WORLDS))
    if len(rows) != len(keys) or set(by_key) != keys:
        raise ValueError("Missing or repeated life")
    print("Reward/step. Post: immediate reward, correct, first 48 correct. Delayed: correct, early, late.")
    for w in WORLDS:
        for p in policies:
            group = [by_key[i, p, w] for i in range(N)]
            for r in group:
                ref = by_key[r.tape, target, "steady"]
                if r.steps != ref.steps or r.post != ref.post or r.post < 48:
                    raise ValueError("Mismatched opportunities")
            scores = [
                mean(r.earned / r.steps for r in group),
                mean(r.post_earned / r.post for r in group),
                mean(r.direct / r.post for r in group),
            ]
            scores.extend(
                mean(getattr(r, k) for r in group) / length
                for k, length in [("first", 48), ("delayed", TRIALS), ("early", 48), ("late", 96)]
            )
            print(f"{w:7} {p:10}", *(f"{v:.4f}" for v in scores))
    print(f"{target.capitalize()} minus control, lifetime reward per step; paired SE over whole histories.")
    for p in policies[:-1]:
        d = [
            [(by_key[i, target, w].earned - by_key[i, p, w].earned) / by_key[i, p, w].steps for i in range(N)]
            for w in WORLDS
        ]
        mix = list(map(mean, zip(*d)))
        print(
            f"{p:10} balanced {paired(mix)} ({sum(x > 0 for x in mix)} wins, {sum(x == 0 for x in mix)} ties), "
            f"steady {paired(d[0])}, better {paired(d[1])}"
        )


def example(i):
    for r in pair(i, "season", Tape(i, start=START)):
        print(r)


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
