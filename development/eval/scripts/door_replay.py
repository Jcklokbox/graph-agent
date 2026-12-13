"""Post-hoc diagnosis of the *current* controller on the recorded door trajectories.

No new conditions, overrides, or feedback. A divergent replay is an error,
not a reason to interpret newly obtained scores as the historical result.
"""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path

from eval.scripts.door_probe import BLOCKS, END, POLICIES, PROBES, RETURN, WORLDS, Episode, Scene, summarize
from graph_agent import Agent


def inspect(agent, expected, counts):
    decision = agent.last_decision
    if str(decision.action) != expected:
        raise ValueError("Controller no longer makes the recorded choice")
    counts["choices"] += 1
    counts["tied"] += len(decision.ties) == 2
    counts["tested_action_split"] += decision.plan.split_log_evidence is not None
    counts["control_slots"] += any(i is not None for i in decision.plan.controlled_sensors)


def replay(row):
    scene = Scene(row.block)
    agent = Agent(4, 2, 3, seed=scene.seed)
    actual, probes = Counter(), Counter()
    reward = 0.5
    for t in range(END):
        x = scene.observation(t, reward)
        if t:
            agent.learn(x)
        action = agent.step(x)
        reward = scene.payoff(row.world, t, action)
        if str(action) != row.actions[t] or str(reward) != row.rewards[t]:
            raise ValueError(f"Replay diverged: block {row.block}, {row.world}, trial {t}")
        if t >= RETURN:
            inspect(agent, row.actions[t], actual)

    for k, p in enumerate(PROBES):
        query = deepcopy(agent)
        y = scene.observation(END, reward, p)
        query.learn(y)
        query.step(y)
        inspect(query, row.probes[k], probes)
    return row.world, actual, probes


def read_records(folder):
    records = [Episode(**json.loads(s)) for s in (folder / "episodes.jsonl").read_text().splitlines()]
    required = Counter(product(range(BLOCKS), POLICIES, WORLDS))
    if Counter((r.block, r.policy, r.world) for r in records) != required:
        raise ValueError("Missing, duplicate or unexpected episode")
    if summarize(records) != json.loads((folder / "summary.json").read_text()):
        raise ValueError("The published summary does not match the episode journal")
    return records


def main():
    rows = read_records(Path(__file__).resolve().parents[2] / "results" / "doors")
    totals = {world: (Counter(), Counter()) for world in WORLDS}
    with ProcessPoolExecutor(4) as pool:
        for world, actual, probes in pool.map(replay, [r for r in rows if r.policy == "current"]):
            totals[world][0].update(actual)
            totals[world][1].update(probes)
    print("Journal matches summary. Recorded current choices and outcomes reproduced.")
    for name, (actual, probes) in totals.items():
        print(name, "real trials 48..95", dict(actual), "probes", dict(probes))


if __name__ == "__main__":
    main()
