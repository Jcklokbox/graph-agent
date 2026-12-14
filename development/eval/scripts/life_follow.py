"""What does leaving the option of another paid observation change?

From development/: python -m eval.scripts.life_follow --example 0
"""

from pathlib import Path
from random import Random

from eval.scripts.return_fork import START, N, summary
from eval.scripts.revision_probe import Result, history, main, read
from research.follow_agent import FollowAgent
from research.life_agent import LifeAgent, SeparateAgent

HISTORY = Path(__file__).resolve().parents[2] / "results/return/revisit.csv"
EARLIER = ("season", "thompson", "local")
NEW = {"separate": SeparateAgent, "life": LifeAgent, "follow": FollowAgent}


def actor(n, seed, p):
    return NEW[p](n, seed)


def block(i):
    return [r for p in NEW for r in history(i, p, start=START, factory=actor)]


def display(rows):
    if any(r.policy not in NEW for r in rows):
        raise ValueError("Unexpected comparison")
    old = [r for r in read(HISTORY, Result) if r.policy in EARLIER]
    summary(rows + old, (*EARLIER, *NEW))


def example(i):
    # Compare at the exact same frozen decision, including the sampled
    # future responses. Do not retrain an alternative history.
    rng = Random(2493000 + i)
    agent = FollowAgent(2, seed=rng.getrandbits(32))
    x = (0, 1, 0.5)
    for t in range(240):
        u = agent.step(x)
        d = agent.last_decision.offer
        old = tuple(s + d.returns * d.current.weights[1] * q.gain for s, q in zip(d.base, d.trials))
        if old[u] + 1e-10 < old[1 - u] and d.ties == (u,):
            print(f"Visit {t + 1}. With no later observation: {old}.")
            print(agent.last_decision.explain())
            return
        y = int(rng.random() < (0.65 if u else 0.35))
        x = (*x[:2], y)
        agent.learn(x)
    print("No strict reversal.")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
