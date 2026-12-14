"""Do independent clocks help the actor on new, matched meadow lives?

From development/: python -m eval.scripts.life_confirm --example 0
"""

from dataclasses import replace

from eval.scripts.life_meadow import Meadow, N, Result, live
from eval.scripts.life_meadow import display as compare
from eval.scripts.return_scale import EveryStep, every_step
from eval.scripts.revision_probe import main
from research.life_agent import LifeAgent, SeparateAgent

START = 2561000


class NoValue(SeparateAgent):
    def useful_repeats(self, origin, forecast):
        return 0.0


class AllValue(SeparateAgent):
    def useful_repeats(self, origin, forecast):
        return every_step(self.retention, self.motion.events)


ACTORS = {
    "every": EveryStep,
    "life": LifeAgent,
    "no-value": NoValue,
    "all-value": AllValue,
    "separate": SeparateAgent,
}


def run(i, world, p):
    return live(i, world, p, ACTORS[p](3, world.seed))


def block(i):
    world = Meadow(i, start=START)
    return [r for p in ACTORS for r in run(i, world, p)]


def display(rows):
    compare(rows, policies=tuple(ACTORS))


def example(i):
    # Reprice the frozen offer. Do not query another learner or draw
    # a second response, and do not read the site's hidden state.
    class Trace(SeparateAgent):
        def step(self, x):
            u = super().step(x)
            d = self.last_decision.offer
            elapsed = self.motion.events
            for name, count in (
                ("All", every_step(self.retention, elapsed)),
                ("Mean", d.current.plain.useful),
            ):
                if name in shown or d.ties != (u,):
                    continue
                alt = replace(d, returns=count)
                if alt.ties != (1 - u,):
                    continue
                shown.add(name)
                print(f"Decision {elapsed + 1} at {x[:-1]}. Same history and replies. Before the outcome.")
                print(d.current.plain.explain())
                print(f"Ordinary weight {d.current.weights[1]:.3f}, base scores {d.base}")
                for label, q in (("Separate", d), (name, alt)):
                    print(
                        f"{label}: repeats {q.returns}; credits {q.credit}; scores {q.scores}; choose {q.ties[0]}."
                    )
            return u

    shown = set()
    world = Meadow(i, start=START)
    rows = live(i, world, "separate", Trace(3, world.seed))
    if not shown:
        print("No strict reversal.")
    print(*rows, sep="\n")


if __name__ == "__main__":
    main(__doc__, N, block, display, example, Result)
