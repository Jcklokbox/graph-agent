"""Did path-only speculation buy useful changes, or just buy more?

From development/: python -m eval.scripts.revision_quiet --example 0
"""

from itertools import product
from statistics import mean

from eval.scripts.quiet_cost import Myopic, adjusted
from eval.scripts.quiet_probe import WORLDS, Result, check_silence, paired, scene_for, summarize
from eval.scripts.revision_contrast import ImaginePaths
from eval.scripts.revision_probe import main
from eval.scripts.signal_probe import LENGTH, episode
from research.event_agent import EventAgent
from research.origin_agent import OriginAgent

N = 24
START = 1776000
POLICIES = ("paths", "myopic", "share", "imagine")


def agent(p, seed):
    if p == "myopic":
        return Myopic(2, seed)
    if p == "paths":
        return OriginAgent(2, seed, pairs=True)
    return {"share": EventAgent, "imagine": ImaginePaths}[p](2, seed, share=True)


def pair(i, p, start=START):
    s = scene_for(i, start)
    trials = [episode(s, w, p, agent=agent(p, s.seed)) for w in WORLDS]
    check_silence(s, *trials)
    return [summarize(i, s, t) for t in trials]


def block(i):
    return [r for p in POLICIES for r in pair(i, p)]


def summary(rows, policies):
    by_key = {(r.tape, r.policy, r.world): r for r in rows}
    keys = set(product(range(N), policies, WORLDS))
    if len(rows) != len(keys) or set(by_key) != keys:
        raise ValueError("Missing or repeated pair")
    print("Reward/trip, price adjustment, paid count, late purchase rate, never back.")
    for w in WORLDS:
        for p in policies:
            group = [by_key[i, p, w] for i in range(N)]
            late = sum(r.late for r in group) / sum(r.late_possible for r in group)
            print(
                f"{w:7} {p:8} {mean(r.earned for r in group) / LENGTH:.4f} "
                f"{mean(map(adjusted, group)):.4f} {mean(r.purchases for r in group):6.1f} "
                f"{late:.3f} {sum(not r.later for r in group)}/{N}"
            )
    compare(by_key, policies, "Actual reward", lambda r: r.earned / LENGTH)
    compare(by_key, policies, "Price-adjusted check", adjusted)


def compare(by_key, policies, label, score):
    target = policies[-1]
    print(f"{label}/trip. {target.capitalize()} minus control, paired SE.")
    for p in policies[:-1]:
        d = [[score(by_key[i, target, w]) - score(by_key[i, p, w]) for i in range(N)] for w in WORLDS]
        balanced = list(map(mean, zip(*d)))
        print(f"{p:8} absent {paired(d[0])}, appear {paired(d[1])}, balanced {paired(balanced)}")


def display(rows):
    summary(rows, POLICIES)


def example(i):
    for r in pair(i, "imagine"):
        print(r)


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
