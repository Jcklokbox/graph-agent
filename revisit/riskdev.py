"""An exposed economic screen. Do not mix it into either qualification.

Usage: point PYTHONPATH at the prepared graph-agent candidate's
development directory, then run python -m revisit.riskdev.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from math import sqrt
from pathlib import Path
from random import Random
from statistics import fmean

from development.research.revisit_agent import Views
from revisit.lives import SETS, TASKS, Season, play, tape
from revisit.report import estimate
from revisit.scoring import pack, score
from revisit.stack import Stack
from revisit.track import canonical, factory


class Radar:
    """Plain notebook with the proposed uncertainty premium and no history."""

    def __init__(self, seed):
        self.rng = Random(seed)
        self.book = Views(3, True)

    def step(self, x):
        self.book.read(x[:3], 0.0)
        scores = []
        for a in range(2):
            cells = [(w, row.rate(a), row.missed[a]) for w, row in zip(self.book.weights, self.book.rows)]
            mean = sum(w * p for w, p, _ in cells)
            scores.append(mean + sqrt(sum(w * ((mean - p) ** 2 + 0.04**2 * m) for w, p, m in cells)))
        gap = scores[1] - scores[0]
        self.a = self.rng.randrange(2) if abs(gap) <= 1.0e-12 else int(gap > 0)
        return self.a

    def learn(self, y):
        self.book.learn(self.a, y[-1], 0.95)


class Linked:
    """Candidate's new sensory representation alone. No previous visits, cues or paths beyond the table."""

    def __init__(self, seed):
        from graph_agent.revisit import _Views

        self.rng = Random(seed)
        self.book = _Views(3, 2)

    def step(self, x):
        p, b, _ = self.book.read(x[:3], 0.04)
        gap = (p[1] + b[1]) - (p[0] + b[0])
        self.a = self.rng.randrange(2) if abs(gap) <= 1.0e-12 else int(gap > 0)
        return self.a

    def learn(self, y):
        self.book.learn(self.a, y[-1], 0.95)


def mixed(build):
    """Previous 12 exposed mixed lives, not used as fresh qualification."""
    from eval.scripts.effect_refresh import SITES, START, Field, run

    trials = [
        run(i, Field(i, start=START, roles=SITES), "candidate", factory=lambda d, s: build(s))
        for i in range(12)
    ]
    out = {
        k: 100.0 * fmean(getattr(t, k) for t in trials)
        for k in ("spent", "plant", "steady", "silent", "answer", "early")
    }
    out["earned"] = 100.0 * fmean(t.earned / t.steps for t in trials)
    out["passed"] = out["earned"] > 58.8 and out["answer"] >= 81.0 and out["silent"] >= 60.0
    return out


DEV = {
    "open-still": Season(144, (3, 6), 1, 3, 1, True),
    "open-rush": Season(192, (4, 6), 3, 4, 2, False),
    "open-drought": Season(272, (3, 7), 4, 2, 3, False),
}
N_DEV = 16
ACTORS = ("candidate", "revisit", "views", "radar", "stack")


def factory_plus(key):
    if key == "candidate":
        from graph_agent.revisit import RevisitAgent

        return partial(RevisitAgent, 4, 2, 3)
    if key == "linked":
        return Linked
    if key == "stack":
        return Stack
    if key == "radar":
        return Radar
    return factory(key)


def group(job):
    key, cohort, spec, i = job
    build = factory_plus(key)
    SETS[cohort] = spec
    try:
        cases = [tape(cohort, i, f) for f in TASKS]
    finally:
        del SETS[cohort]
    rows = [score(game, pack(play(game, build, False) + play(game, build, True))) for game in cases]
    direct = rows[:6]
    episode = {
        k: fmean(r[k] for r in rows) for k in ("earned", "steady", "post_changed", "post_steady", "expected")
    }
    episode["direct"] = fmean(r["earned"] for r in direct)
    episode["direct_post"] = fmean(r["post_changed"] for r in direct)
    for k in ("acquisition", "hold", "use", "delay"):
        episode[k] = rows[TASKS.index("return")][k]
    return key, cohort, i, episode


def analyze(rows, cohorts, actors):
    reports = {}
    for key in actors:
        summary = {}
        for column in rows[key, next(iter(cohorts)), 0]:
            sample = {s: [rows[key, s, i][column] for i in range(N_DEV)] for s in cohorts}
            gap = {
                s: [rows["candidate", s, i][column] - v for i, v in enumerate(vals)]
                for s, vals in sample.items()
            }
            summary[column] = {"value": estimate(sample)["mean"], "difference": estimate(gap)}
        reports[key] = summary
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--study", choices=("credits", "links"), default="credits")
    args = parser.parse_args()
    import graph_agent.revisit

    credits = args.study == "credits"
    cohorts = (
        DEV if credits else {name.replace("open-", "open-link-"): season for name, season in DEV.items()}
    )
    actors = ACTORS if credits else (*ACTORS, "linked")
    jobs = [(k, c, spec, i) for i in range(N_DEV) for c, spec in cohorts.items() for k in actors]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        table = {(k, c, i): v for k, c, i, v in pool.map(group, jobs)}
    results = analyze(table, cohorts, actors)
    vs = results["views"]
    check = (
        vs["post_changed"]["difference"]["mean"] >= 0.5
        and vs["direct"]["difference"]["mean"] > 0
        and min(results[k]["steady"]["difference"]["mean"] for k in actors) > -1
    )
    code = sha256(Path(graph_agent.revisit.__file__).read_bytes()).hexdigest()
    report = {"actor": code, "screen": check, "results": results}
    if not credits:
        report["mixed"] = mixed(factory_plus("candidate"))
        report["qualified_for_study"] = check and report["mixed"]["passed"]
    if args.json:
        print(canonical(report).decode())
    else:
        print("Open screen only:", code)
        print("policy       paid    steady   post     direct   now.post   prep      hold    adopt    delay")
        for key, row in results.items():
            print(
                f"{key:12s}",
                *(
                    f"{row[k]['value']:7.2f}"
                    for k in (
                        "earned",
                        "steady",
                        "post_changed",
                        "direct",
                        "direct_post",
                        "acquisition",
                        "hold",
                        "use",
                        "delay",
                    )
                ),
            )
        print("Development payout screen:", check)
        if credits:
            print("The prior mixed guard is a separate requirement.")
        else:
            print("Prior mixed guard:", report["mixed"])


if __name__ == "__main__":
    main()
