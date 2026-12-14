"""Retention test on the earlier paired lives, not fresh evidence.

From development/: python -m eval.scripts.life_replay --example 0
"""

from dataclasses import replace
from pathlib import Path

from eval.scripts import return_mild, return_together
from eval.scripts.return_scale import every_step
from eval.scripts.return_together import N, Result, State, Tape, pair
from eval.scripts.revision_probe import main, read
from research.life_agent import LifeAgent

HISTORY = Path(__file__).resolve().parents[2] / "results/return"
SERIES = {"together": (return_together.START, 0.95), "mild": (return_mild.START, return_mild.BETTER)}


class NoCredit(LifeAgent):
    def useful_repeats(self, origin, forecast):
        return 0.0


class AllSteps(LifeAgent):
    def useful_repeats(self, origin, forecast):
        return every_step(self.retention, self.motion.events)


NEW = {"none": NoCredit, "all": AllSteps, "life": LifeAgent}


def run(i, kind, p, *, pilot=None):
    start, high = SERIES[kind]
    tape = Tape(i, start=start if pilot is None else pilot)
    agent = NEW[p](3, tape.seed)
    state = State(agent, (*tape.rounds[0].frames[0], 0.5))
    rows = pair(i, p, tape, better_rate=high, start=state)
    return [replace(r, world=kind + ":" + r.world) for r in rows]


def block(i):
    return [r for kind in SERIES for p in NEW for r in run(i, kind, p)]


def display(rows):
    if any(r.policy not in NEW or r.world.partition(":")[0] not in SERIES for r in rows):
        raise ValueError("Unexpected comparison")
    for kind, (_, high) in SERIES.items():
        print(f"Improved alternative {high:.2f}; previous tapes and policies reused.")
        controls = ["season", "thompson", "informed"]
        old = [r for r in read(HISTORY / (kind + ".csv"), Result) if r.policy in controls]
        if kind == "together":
            controls.append("every")
            old += read(HISTORY / "scale.csv", Result)
        prefix = kind + ":"
        current = [replace(r, world=r.world.removeprefix(prefix)) for r in rows if r.world.startswith(prefix)]
        return_together.display(old + current, policies=(*controls, *NEW))


def example(i):
    print(*run(i, "together", "life"), sep="\n")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
