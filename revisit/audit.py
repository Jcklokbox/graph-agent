"""Additional open checks. Nothing here changes the registered verdict."""

import argparse
import ast
import json
from dataclasses import replace
from itertools import permutations, product
from statistics import mean

from field_panel.metrics import interval, summary
from field_panel.run import guard_counts
from field_panel.worlds import BUNDLES, bundle
from revisit.lives import TASKS, play, tape
from revisit.track import ROOT, factory


def relabel(game, order, mask, swap):
    offers = tuple(
        replace(o, frame=tuple(o.frame[k] ^ v for k, v in zip(order, mask, strict=True)), main=o.main ^ swap)
        for o in game.offers
    )
    coins = tuple((u[swap], u[1 - swap]) for u in game.coins)
    return replace(game, offers=offers, coins=coins)


def equivariance(key="revisit"):
    # Couple fair tie breaks in world coordinates, not arbitrary 0/1 labels.
    class Mirror:
        def __init__(self, rng):
            self.rng = rng

        def randrange(self, n):
            if n != 2:
                raise ValueError("Not a binary tie")
            return 1 - self.rng.randrange(n)

    make = factory(key)

    def reflected(seed):
        actor = make(seed)
        actor.rng = Mirror(actor.rng)
        return actor

    count, steps = 0, 0
    for family in TASKS:
        game = tape("practice", 23, family)
        acts, paid = play(game, make, True)
        for perm in permutations(range(3)):
            for mask in product((0, 1), repeat=3):
                for swap in (0, 1):
                    world = relabel(game, perm, mask, swap)
                    a, r = play(world, reflected if swap else make, True)
                    if r != paid or any(int(u) ^ int(v) != swap for u, v in zip(a, acts, strict=True)):
                        raise ValueError((family, perm, mask, swap))
                    count += 1
                    steps += len(a)
    return count, steps


def published():
    archive = ROOT / "field_panel" / "data" / "first" / "summary.json"
    old = json.loads(archive.read_bytes())
    if old["cohort"] != "first" or old["panel"] != "field-1.0":
        raise ValueError("Not the exposed Field Panel")
    rows = {}
    renew = old["actors"]["renew"]
    for k in ("revisit", "views", "no-clock", "no-motion"):
        samples = [
            {(r["task"], r["branch"]): r for r in bundle("first", i, k, factory(k))} for i in range(BUNDLES)
        ]
        result = summary(samples)
        paired = [a - b for a, b in zip(result["observations"], renew["observations"], strict=True)]
        result["vs_renew"] = interval(paired)
        result["bundle_wins"] = sum(d > 0 for d in paired)
        result["site_reward"] = {
            task: 100
            * mean(
                sum(r["rewards"].count("1") for (t, _), r in sample.items() if t == task)
                / sum(len(r["rewards"]) for (t, _), r in sample.items() if t == task)
                for sample in samples
            )
            for task in result["scores"]
        }
        rows[k] = result
    path = ROOT / "development" / "research" / "revisit_agent.py"
    source = path.read_text()
    guards, numeric = guard_counts(ast.parse(source))
    return {
        "panel": "field-1.0/first (exposed)",
        "source_lines": len(source.splitlines()),
        "guards": guards,
        "numeric_guards": numeric,
        "reference": renew,
        "experimental": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rename", action="store_true", help="test each sensor and action recoding on rehearsal trajectories"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.rename:
        n, steps = equivariance()
        print(f"Matched {n} recoded trajectories ({steps} decisions).")
    else:
        card = published()
        if args.json:
            print(json.dumps(card, allow_nan=False, sort_keys=True))
        else:
            print(card["panel"])
            for name, data in {"renew": card["reference"], **card["experimental"]}.items():
                print(name, f"{data['rewards'][0]:.2f}/100", f"{data['coverage']}/7")
            print("Acquisition / post / control / failed gates")
            for name, row in card["experimental"]["revisit"]["scores"].items():
                print(f"{name:10}", *(f"{100 * row[k]:5.1f}" for k in ("a", "b", "n")), row["failed"])
