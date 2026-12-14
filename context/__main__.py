"""Replay the two old outsiders on one open calendar. No release claims."""

import argparse
from dataclasses import replace

from graph_agent.revisit import _ties
from graph_agent.routes import ContextAgent

from context.baton import STILL, WINDOW, Offer
from context.confirm import oldest


class Recorder(ContextAgent):
    """Observe decisions before payment without feeding anything back."""

    def __init__(self, *args):
        super().__init__(*args)
        self.log = []

    def step(self, x):
        action = super().step(x)
        self.log.append(self.last_decision)
        return action


def demo(i, detail=False):
    w = Offer(i, "daily:practice:relay-noise")
    print(f"Practice calendar {i}; zero-based. The following labels are for the viewer only.")
    print(f"Old winners for two cues: {w.best}; old outsiders {w.outsiders}. Change at visit {w.cut}.")

    def play(plan):
        actor = Recorder(5, 4, w.index, w.seed)
        tape, moves, _, _ = w.visit(plan, actor=actor)
        if len(actor.log) != w.total:
            raise RuntimeError("Missing frames")
        return tape, moves, actor.log

    steady = play(STILL)
    for x in w.outsiders:
        print(f"\nCommand {x} becomes profitable:")
        shared = play((x, x))
        first = w.prefix(shared[0], steady[0])
        if first is None:
            print("  No revealing payment; no evidence of transfer.")
            continue
        lead = w.legs[first].sign
        one = play((None, x) if lead else (x, None))
        change = w.prefix(shared[0], one[0])
        if w.prefix(one[0], steady[0]) != first:
            raise RuntimeError("Different initial evidence")
        tail = range(first + 1, w.spec.encounters)
        times = [t for t in tail if w.legs[t].sign != lead][:WINDOW]
        print(
            f"  Visit {first}, cue {lead}: {x} pays {shared[0][1][first]:.3f},"
            f" not {steady[0][1][first]:.3f}."
        )
        print(f"  Next decisions under cue {1 - lead}:")
        pairs = (("nothing changed", steady), ("only first changed", one), ("both changed", shared))
        for label, life in pairs:
            print(f"    {label:<20}", " ".join(str(life[1][t]) for t in times))
        at = next((t for t in times if one[1][t] == x), None)
        if at is None:
            print("  No check in the available window.")
            continue
        offset = sum(len(z.frames) for z in w.legs[:at]) + w.legs[at].fork
        decision = one[2][offset]
        if shared[2][offset] != decision or change is not None and change < at:
            raise RuntimeError("Information from the future")
        print(
            f"  Visit {at}, step {offset}: same decision, {x}."
            f" If shared, pays {shared[0][1][at]:.3f}; if local, {one[0][1][at]:.3f}."
        )
        q = decision.marked
        if q is None:
            print("  No direct peer invitation here.")
        else:
            local = replace(q, eligible=(False,) * 4, check=(0.0,) * 4)
            print(
                f"  Best at this same history: full {decision.ties},"
                f" remove invitation and reserve {_ties(local.scores)}, assign by age {_ties(oldest(q))}."
            )
        if detail:
            print("  With the first good bill:")
            print(decision.explain())
            print("  In the stable twin at the same time:")
            print(steady[2][offset].explain())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("index", type=int, nargs="?", default=0)
    cli.add_argument("--detail", action="store_true")
    args = cli.parse_args()
    demo(args.index, args.detail)
