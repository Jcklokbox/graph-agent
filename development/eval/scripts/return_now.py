"""What if the first trial were postponed just once?

From development/: python -m eval.scripts.return_now --example 0
"""

from copy import deepcopy
from dataclasses import dataclass
from random import Random
from statistics import mean

from eval.scripts.quiet_probe import paired
from eval.scripts.revision_probe import main
from research.return_agent import ReturnAgent
from research.signal_agent import Decision

N, START, WAIT, LATER = 128, 1910000, 24, 24


@dataclass(frozen=True)
class Result:
    tape: int
    waited: int
    reason: str
    premium: float
    cost: float
    immediate_stable: int
    later_stable: int
    immediate_better: int
    later_better: int
    soon: int


def act(agent, incumbent, changed, coin):
    x, action = agent.pending
    p = 0.65 if action == incumbent else 0.95 if changed else 0.35
    y = (*x, int(coin < p))
    agent.learn(y)
    return y


def continue_from(live, incumbent, changed, defer, coins):
    a = deepcopy(live)
    origin, chosen = a.pending
    if chosen == incumbent:
        raise AssertionError("This fork needs a real alternative choice")
    if defer:
        # Evaluation-only intervention. This branch is taught the action
        # actually executed and its own payoff. All later choices are free.
        a.pending = origin, incumbent
        a.last_decision = Decision(incumbent, a.last_decision.offer)
    x = act(a, incumbent, changed, coins[0])
    now = x[-1]
    later = 0
    soon = 0
    for j, c in enumerate(coins[1:]):
        u = a.step(x)
        soon += int(j < 4 and u != incumbent)
        x = act(a, incumbent, changed, c)
        later += x[-1]
    if a.motion.events != live.motion.events + len(coins):
        raise AssertionError("Every decision needs one outcome")
    return now, later, soon


def assess(i, start=START, trace=False):
    rng = Random(start + i)
    seed, best = rng.getrandbits(32), rng.randrange(2)
    x = rng.randrange(2), rng.randrange(2), 0.5
    agent = ReturnAgent(2, seed)
    for _ in range(rng.randint(72, 120)):
        agent.step(x)
        x = act(agent, best, False, rng.random())
    coins = [rng.random() for _ in range(WAIT + LATER)]
    for j in range(WAIT):
        action = agent.step(x)
        if action == best:
            # Until this action is abandoned, the two worlds coincide.
            x = act(agent, best, False, coins[j])
            continue
        d = agent.last_decision.offer
        cost = d.base[best] - d.base[action]
        extra = d.credit[action] - d.credit[best]
        reason = "credit" if cost > 1e-10 and extra > cost + 1e-10 else "other"
        if trace:
            print(f"Visit {j + 1} after fork; {reason}; start from the same observation.")
            print(agent.last_decision.explain())
        branch = coins[j : j + LATER + 1]
        scores = []
        for changed in (False, True):
            now = continue_from(agent, best, changed, False, branch)
            defer = continue_from(agent, best, changed, True, branch)
            scores.extend((now[0] - defer[0], now[1] - defer[1]))
            if not changed:
                soon = int(defer[2] > 0)
            if trace:
                print(f"Improved={changed}. Reward now, next {LATER}, tries in next four: {now} vs {defer}")
        return Result(i, j, reason, extra, cost, *scores, soon)
    return Result(i, WAIT, "none", 0.0, 0.0, 0, 0, 0, 0, 0)


def block(i):
    return [assess(i)]


def display(rows):
    if len(rows) != N or {r.tape for r in rows} != set(range(N)):
        raise ValueError("Missing or repeated tape")
    if not all(
        r.reason in ("none", "other", "credit")
        and (r.reason == "none") == (r.waited == WAIT)
        and (r.reason != "credit" or r.premium > r.cost > 0)
        for r in rows
    ):
        raise ValueError("Inconsistent intervention")
    print(f"No attempt within {WAIT}: {sum(r.reason == 'none' for r in rows)}/{N}")
    print("Take minus defer once: actual immediate, later, total; paired SE over eligible tapes.")
    for reason in ("credit", "other"):
        subset = [r for r in rows if r.reason == reason]
        print(
            f"{reason}: {len(subset)}/{N}, returned within four after deferral: {sum(r.soon for r in subset)}"
        )
        if len(subset) < 2:
            continue
        print(
            f"  base cost {mean(r.cost for r in subset):+.4f}, difference in trial credit {mean(r.premium for r in subset):+.4f}"
        )
        for world in ("stable", "better"):
            immediate = [getattr(r, "immediate_" + world) for r in subset]
            later = [getattr(r, "later_" + world) for r in subset]
            total = [a + b for a, b in zip(immediate, later)]
            print(f"  {world} {paired(immediate)}, later {paired(later)}, total {paired(total)}")


def example(i):
    print(assess(i, trace=True))


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
