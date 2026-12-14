"""Walk one reproducible decision from the specification's closed-loop example (§9.1)."""

import argparse
import json
from dataclasses import asdict
from itertools import islice

import numpy as np


def example(agent, steps):
    """Three positions. Two external cues change the payoff at position zero."""
    position = 0
    observation = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.5])
    for t in range(steps):
        action = agent.step(observation)
        position = (position + action) % 3
        reward = (float(observation[3] and not observation[4]), 0.5, 0.45)[position]
        outcome = np.array(
            [position == 0, position == 1, position == 2, (t + 1) % 7 < 2, (t + 1) % 11 < 3, reward]
        )
        agent.learn(outcome)
        yield observation, agent.last_decision, outcome
        observation = outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        choices=("default", "revisit", "context"),
        default="default",
        help="Use the optional experimental binary-sensor policy",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--step", type=int, default=37, help="zero-based decision index (0 to 95)")
    parser.add_argument("--json", action="store_true", help="include all scores and their decision terms")
    args = parser.parse_args()
    if args.seed < 0 or not 0 <= args.step <= 95:
        parser.error("seed must be non-negative and step must be between 0 and 95")
    if args.policy == "context":
        from .routes import ContextAgent

        policy = ContextAgent
    elif args.policy == "revisit":
        from .revisit import RevisitAgent

        policy = RevisitAgent
    else:
        from .agent import Agent

        policy = Agent
    agent = policy(n_inputs=6, n_actions=3, value_index=5, seed=args.seed)
    observation, decision, outcome = next(islice(example(agent, 96), args.step, None))
    if args.json:
        audit = {}
        if args.policy == "revisit":
            audit = {"before_clock": decision.before_clock, "recheck": decision.recheck}
        elif args.policy == "context":
            audit = {"recheck": decision.recheck, "account": type(decision.chosen).__name__}
        print(
            json.dumps(
                dict(
                    seed=args.seed,
                    step=args.step,
                    observation=observation.tolist(),
                    **asdict(decision),
                    **audit,
                    scores=decision.scores,
                    ties=decision.ties,
                    outcome=outcome.tolist(),
                ),
                allow_nan=False,
                indent=2,
            )
        )
    else:
        print(f"Seed {args.seed}, step {args.step}; input {observation.tolist()}.")
        print(decision.explain())
        print(f"Observed afterwards: {outcome.tolist()} (reward {outcome[-1]:g}).")


if __name__ == "__main__":
    main()
