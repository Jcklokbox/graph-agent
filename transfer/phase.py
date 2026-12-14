"""Inspect both sides of each paid switch, including the first discrepancy.

Pure evaluator over existing receipts. A role-dependent outcome on an
action not taken is never used to update an actor or fill in a tape.
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from transfer.cycle import Cycle
from transfer.panel import panel


def inspect(case, plan, data):
    area, i, task, law, _ = case
    world = Cycle(plan["namespace"],area,i,task,law)
    tapes = data["tapes"]
    _, score = world.pair(saved=tapes)
    if score != data["score"]:
        raise ValueError(f"{case}: changed outcome")
    moves = [[int(actions[t]) for t in world.when] for actions,_ in tapes]
    for phase in (1,2):
        change, prior = moves[phase], moves[phase-1]
        dates = [j for j in world.spans[phase] if world.affected[j]]
        delta = [j for j in dates if tapes[phase][1][j] != tapes[phase-1][1][j]]
        first = delta[0] if delta else None
        want = world.want[phase]
        def rates(pool):
            return (100*fmean(change[j] == want[j] for j in pool),
                    100*fmean(prior[j] == want[j] for j in pool))
        guard = [j for j in world.spans[phase] if not world.affected[j]]
        early, absent = rates(dates[:16])
        live, paired = rates(dates[-16:])
        yield phase, dict(no_discrepancy=int(first is None),
                          prior_misses=len(dates) if first is None else dates.index(first),
                          before=100*int(prior[dates[0]] == want[dates[0]]),
                          first=early, shadow=absent, final=live, shadow_end=paired,
                          guard=rates(guard[-16:])[0], earned=score["earned"])


def report(root):
    plan, rows = panel(root)
    groups = defaultdict(list)
    for case,data in rows.items():
        area,i,task,law,method = case
        for phase,metrics in inspect(case,plan,data):
            order = law.split("_")[1:]
            groups[order[phase%2], method, phase].append(metrics)
            if metrics["final"] != data["score"]["switch" if phase == 1 else "returned"]:
                raise ValueError("Mismatched final control")
    print("new_role method phase n", *next(iter(groups.values()))[0])
    for key,rows in sorted(groups.items()):
        print(*key, len(rows), *(round(fmean(v[col] for v in rows),2) for col in rows[0]))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    report(**vars(cli.parse_args()))
