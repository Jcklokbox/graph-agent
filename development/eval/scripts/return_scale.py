"""What if every step counted as a return to the current situation?

From development/: python -m eval.scripts.return_scale --example 0
"""

from dataclasses import replace
from pathlib import Path
from random import Random

from eval.scripts.return_together import START, N, Result, State, pair, play
from eval.scripts.return_together import display as compare
from eval.scripts.revision_blind import Tape
from eval.scripts.revision_probe import main, read
from research.season_agent import SeasonAgent

HISTORY = Path(__file__).resolve().parents[2] / "results/return/together.csv"


def every_step(r, elapsed):
    return r * (1 - r**elapsed) / (1 - r)


class EveryStep(SeasonAgent):
    """Same discount and warmup. Ignore which scenes actually recurred."""

    def repeats(self, x):
        return every_step(self.retention, self.motion.events)


def block(i):
    tape = Tape(i, start=START)
    actor = EveryStep(3, tape.seed)
    state = State(actor, (*tape.rounds[0].frames[0], 0.5))
    return pair(i, "every", tape, start=state)


def display(rows):
    if any(r.policy != "every" for r in rows):
        raise ValueError("Unexpected comparison")
    reference = [r for r in read(HISTORY, Result) if r.policy in ("off", "season")]
    compare(rows + reference, policies=("off", "every", "season"))


def example(i):
    # Read a frozen offer before the outcome. Do not query or train a
    # second actor: its earlier choices could have changed the history.
    class Trace(SeasonAgent):
        shown = False

        def step(self, x):
            u = super().step(x)
            if not self.shown:
                d = self.last_decision.offer
                n = every_step(self.retention, self.motion.events)
                other = replace(d, returns=n)
                if d.ties == (u,) and other.ties == (1 - u,):
                    self.shown = True
                    print(f"Same history through {self.motion.events} steps. No outcome yet.")
                    print(self.last_decision.explain())
                    print(
                        f"All steps: {n:.2f} repeats; credits {other.credit}; scores {other.scores}; would choose {1 - u}."
                    )
            return u

    tape = Tape(i, start=START)
    rng = Random(tape.seed + 281)
    change, best = rng.randint(136, 184), rng.randrange(2)
    s = State(Trace(3, tape.seed), (*tape.rounds[0].frames[0], 0.5))
    play(s, tape, range(change), best)
    if not s.agent.shown:
        print("No strict reversal in the common history.")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
