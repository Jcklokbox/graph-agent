"""Separate qualification for the packaged multi-action variant. See TRANSFER.md."""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from hashlib import sha256
from math import sqrt
from pathlib import Path
from random import Random
from statistics import fmean
from time import perf_counter

from revisit.report import estimate
from revisit.track import canonical

SCENES = ("plain", "glare", "signal", "tariff", "echo", "path", "tunnel", "ring", "latch")
POPS = (3, 4)
N, H = 32, 240


class World:
    """Pre-draw schedules and potential coins. Never hand the schedule to an actor."""

    def __init__(self, k, i, task, *, practice=False):
        if k not in POPS or not 0 <= i < N or task not in SCENES:
            raise ValueError("Invalid transfer case")

        def seed(tag):
            text = f"return-transfer-1:{practice}:{k}:{i}:{task}:{tag}"
            return int.from_bytes(sha256(text.encode()).digest(), "big")

        self.k, self.task, self.index = k, task, i
        self.seed = seed("actor") % 2**32
        self.n = 1 if i % 2 == 0 else 3
        names = Random(seed("encoding"))
        self.reward = names.randrange(4)
        self.roles = names.sample(range(k), k)
        order = names.sample(range(3), 3)
        mask = names.choices(range(2), k=3)
        self.frames = [tuple(mask[j] ^ ((z >> h) & 1) for j, h in enumerate(order)) for z in range(8)]
        self.target = names.randrange(2)
        rates = Random(seed("prices"))
        self.p = rates.uniform(0.70, 0.80) if task == "tariff" else rates.uniform(0.55, 0.76)
        self.low = rates.uniform(0.4, 0.55) if task == "tariff" else self.p
        self.q = rates.uniform(0.1, self.low - 0.13)
        self.extra = [rates.uniform(0.08, self.low - 0.11) for _ in range(k)]
        self.high = rates.uniform(self.p + 0.1, 0.985)
        self.cut = Random(seed("cut")).randint(72, 167)
        stream = Random(seed("sensors"))
        self.draws = stream.choices(range(8), k=H)
        self.rng = seed("outcomes")

    def walk(self, live, actor=None, replay=None):
        """One true interaction, or read the recorded action bits for a paid replay."""
        if (actor is None) == (replay is None):
            raise ValueError("Choose exactly one source of actions")
        rng = Random(self.rng)
        position = last = 0
        task = self.task
        span = 2 if task == "path" else 3
        actions = []
        outcomes = []
        paid = []
        expected = []
        acquire = []
        old_use = []
        new_use = []
        delay = H - self.cut
        previous = 0.5
        destination = 0
        level = 0.5
        for t, draw in enumerate(self.draws):
            phase = t % span
            status = 0
            immediate = True
            bit = draw & 1
            if task in ("glare", "signal", "tariff"):
                status = draw
            if task == "ring":
                status = position
            if task == "echo":
                bit = self.draws[t - phase] & 1
                status = (4 + bit, 3, 0)[phase]
                immediate = phase == 2
            if task in ("path", "tunnel"):
                status = 0 if not phase else 4 + destination if phase == span - 1 else 3
                immediate = phase == 0
            frame = self.frames[status]
            x = frame[: self.reward] + (previous,) + frame[self.reward :]
            if actor is None:
                a = int(replay[t])
            else:
                if t:
                    actor.learn(x)
                a = actor.step(x)
            if a not in range(self.k):
                raise ValueError("Action outside contract")
            a = int(a)
            choice = self.roles[a]
            if task == "ring":
                position = (position + choice) % self.k
                choice = position
            if immediate:
                conditional = task in ("signal", "echo")
                eligible = not conditional or bit == self.target
                old = bit if conditional else 0
                new = 2 if conditional else 1
                test = choice == new and (task != "latch" or last == new)
                if eligible:
                    if t < self.cut:
                        acquire.append(choice == old)
                    else:
                        old_use.append(choice == old)
                        new_use.append(choice == new)
                        if test:
                            delay = min(delay, t - self.cut)
                rate = self.low if bit else self.p
                if choice == new:
                    rate = self.high if live and eligible and test and t >= self.cut else self.q
                elif choice != old:
                    rate = self.extra[choice]
                last = choice
                if task in ("path", "tunnel"):
                    destination, level = choice, rate
                    rate = 0.5
            else:
                rate = level if task in ("path", "tunnel") and phase == span - 1 else 0.5

            # Equal potential outcomes by physical action and real step. No policy gets the probability.
            numerators = [sum(rng.random() < rate for _ in range(self.n)) for j in range(self.k)]
            win = numerators[a]
            previous = win / self.n
            actions.append(str(a))
            outcomes.append(str(win))
            paid.append(previous)
            expected.append(rate)
        if actor is not None:
            actor.learn(x[: self.reward] + (previous,) + x[self.reward + 1 :])
        if not acquire or not new_use:
            raise ValueError("Unobserved schedule")
        trace = "".join(actions + outcomes)
        if replay is not None and trace != replay:
            raise ValueError("Feedback differs on paid replay")
        return trace, {
            "paid": 100 * fmean(paid),
            "post": 100 * fmean(paid[self.cut :]),
            "expected": 100 * fmean(expected),
            "acquire": 100 * fmean(acquire[-12:]),
            "old": 100 * fmean(old_use),
            "new": 100 * fmean(new_use),
            "delay": delay,
        }

    def pair(self, build=None, saved=None):
        if bool(build) == bool(saved):
            raise ValueError("Either construct actors or check a saved pair")
        if saved is not None and len(saved) != 4 * H:
            raise ValueError("Wrong length")

        def side(live):
            if build:
                return self.walk(live, actor=build(4, self.k, self.reward, self.seed))
            return self.walk(live, replay=saved[2 * H * live : 2 * H * (live + 1)])

        a, u = side(False)
        b, v = side(True)
        for t in range(H):
            if a[t] != b[t]:
                raise ValueError("Actions differ before evidence")
            if a[H + t] != b[H + t]:
                break
        if u["acquire"] != v["acquire"] or u["delay"] != v["delay"]:
            raise ValueError("Inconsistent probes")
        return a + b, {
            "earned": 0.5 * (u["paid"] + v["paid"]),
            "expected": 0.5 * (u["expected"] + v["expected"]),
            "stable": u["paid"],
            "changed": v["paid"],
            "post_stable": u["post"],
            "post_changed": v["post"],
            "acquire": u["acquire"],
            "hold": u["old"],
            "use": v["new"],
            "contrast": v["new"] - u["new"],
            "delay": u["delay"],
        }


class Pad:
    def __init__(self, d, n, v, seed, delay=0, mode="local", price=0.04):
        self.n = n
        self.v = v
        self.delay = delay
        self.mode = mode
        self.price = price
        self.rng = Random(seed)
        self.rows = {}
        self.trail = []

    def step(self, x):
        key = () if self.mode == "all" else tuple(z for i, z in enumerate(x) if i != self.v)
        self.row = self.rows.setdefault(key, [[0.0, 0.0, 0] for _ in range(self.n)])
        q = [(w + 0.5) / (c + 1.0) + self.price * sqrt(k) for w, c, k in self.row]
        self.a = self.rng.choice([a for a, r in enumerate(q) if r >= max(q) - 1.0e-12])
        return self.a

    def learn(self, y):
        self.trail.append((self.row, self.a, float(y[self.v])))
        if len(self.trail) <= self.delay:
            return
        old, a, first = self.trail.pop(0)
        reward = first if self.delay == 0 else 0.5 * (first + float(y[self.v]))
        for j, (w, c, k) in enumerate(old):
            if a == j:
                keep = min(1.0, 32 / (c + 1))
                old[j] = [w * keep + reward, c * keep + 1.0, 0]
            else:
                old[j] = [0.95 * w, 0.95 * c, k + 1]


class Two(Pad):
    def __init__(self, d, n, v, seed):
        super().__init__(d, n, v, seed, delay=1)

    def step(self, x):
        key = tuple(z for i, z in enumerate(x) if i != self.v)
        self.row = self.rows.setdefault(key, [0.95] * self.n)
        self.a = (
            self.rng.randrange(self.n)
            if self.rng.random() < 0.1
            else self.rng.choice([j for j, t in enumerate(self.row) if t == max(self.row)])
        )
        return self.a

    def learn(self, y):
        self.trail.append((self.row, self.a, float(y[self.v])))
        if len(self.trail) > 1:
            old, j, first = self.trail.pop(0)
            old[j] += 0.2 * (first + 0.90 * float(y[self.v]) - old[j])


class Docket(Pad):
    def __init__(self, *args, style="mean", **kw):
        super().__init__(*args, **kw)
        self.active = {}
        self.style = style

    def step(self, x):
        self.f = f = tuple(z for j, z in enumerate(x) if j != self.v)
        if f in self.active:
            a, r, n = self.active.pop(f)
            self.row, self.a = self.rows[f], a
            z = r / n if self.style == "mean" else 0.5 + (r - 0.5 * n) / sqrt(n)
            y = [0.0] * (self.v + 1)
            y[self.v] = z
            super().learn(y)
        return super().step(x)

    def learn(self, y):
        self.active[self.f] = [self.a, 0.0, 0]
        for row in self.active.values():
            row[1] += float(y[self.v])
            row[2] += 1


class Views:
    """Same sensor learner as the optional policy, without history or links."""

    def __init__(self, d, n, v, seed):
        from graph_agent.revisit import _Views

        self.v = v
        self.rng = Random(seed)
        self.book = _Views(d - 1, n)

    def step(self, x):
        p, b = self.book.read(x[: self.v] + x[self.v + 1 :], 0.04)
        q = [a + y for a, y in zip(p, b, strict=True)]
        ties = [a for a, r in enumerate(q) if max(q) - r <= 1.0e-12]
        self.a = self.rng.choice(ties) if len(ties) > 1 else ties[0]
        return self.a

    def learn(self, y):
        self.book.learn(self.a, y[self.v], 0.95)


class Installed:
    """Array conversion only. No observation sent more than once."""

    def __init__(self, *args):
        import numpy as np
        from graph_agent import Agent

        self.model = Agent(*args)
        self.wrap = partial(np.asarray, dtype=float)

    def step(self, x):
        return self.model.step(self.wrap(x))

    def learn(self, y):
        self.model.learn(self.wrap(y))


BOOKS = {
    "views": Views,
    "pooled": partial(Pad, mode="all"),
    "local": Pad,
    "two-step": partial(Pad, delay=1),
    "two": Two,
    "trip": Docket,
    "excess": partial(Docket, style="excess"),
}
SIMPLE = ("revisit", "no-clock", *BOOKS)


def factory(name):
    from graph_agent.revisit import RevisitAgent

    if name in BOOKS:
        return BOOKS[name]
    if name == "revisit":
        return RevisitAgent
    if name == "no-clock":
        return partial(RevisitAgent, price=0.0, retention=1.0)
    if name == "installed":
        return Installed
    raise ValueError(f"No policy {name}")


@cache
def lock():
    import graph_agent

    root = Path(graph_agent.__file__).resolve().parent
    here = Path(__file__).parent
    sources = {str(p.relative_to(root.parent)): p for p in root.rglob("*.py")}
    for filename in ("transfer.py", "TRANSFER.md", "track.py", "report.py"):
        sources["revisit/" + filename] = here / filename
    return sha256(canonical({k: sha256(p.read_bytes()).hexdigest() for k, p in sources.items()})).hexdigest()


def shard(key, *, folder, create=False, practice=False):
    """Atomic one-bundle checkpoint. Recompute the ledger before reuse, not stored summaries."""
    name, k, i = key
    target = folder / f"{name}-{k}-{i:02}.json"
    header = {"source": lock(), "practice": practice, "actor": name, "actions": k, "index": i}
    saved = None
    if target.exists() or not create:
        record = json.loads(target.read_bytes())
        digest = record.pop("digest")
        if digest != sha256(canonical(record)).hexdigest():
            raise ValueError(f"Bad checksum {target}")
        saved = record.pop("pairs")
        if record != header or set(saved) != set(SCENES):
            raise ValueError(f"Unexpected identity {target}")
    draws, stats = {}, {}
    for task in SCENES:
        game = World(k, i, task, practice=practice)
        if saved is not None:
            draws[task], stats[task] = game.pair(saved=saved[task])
        else:
            draws[task], stats[task] = game.pair(build=factory(name))
    if saved is None:
        record = header | {"pairs": draws}
        data = canonical(record | {"digest": sha256(canonical(record)).hexdigest()})
        temporary = target.with_suffix(f".{os.getpid()}.part")
        temporary.write_bytes(data)
        os.replace(temporary, target)
    return key, stats, saved is None


def collect(folder, subjects, run, jobs, practice):
    cases = [(who, k, i) for i in range(2 if practice else N) for k in POPS for who in subjects]
    if run:
        folder.mkdir(exist_ok=True, parents=True)
    data = {name: {} for name in subjects}
    produce = partial(shard, folder=folder, create=run, practice=practice)
    started = perf_counter()
    total = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for index, (key, group, new) in enumerate(pool.map(produce, cases), start=1):
            name, k, i = key
            total += int(new)
            data[name].update({(k, i, task): row for task, row in group.items()})
            if run and (index == len(cases) or index % 32 == 0):
                print(
                    f"{index}/{len(cases)} ({total} new), {perf_counter() - started:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
    return data


def analyze(data, *, practice=False):
    """No pooling over individual decisions. The unit of variance is one matched bundle."""
    count = 2 if practice else N

    def measure(name, field, other=None, scenes=SCENES):
        def read(at):
            return data[name][at][field] - (data[other][at][field] if other else 0.0)

        return estimate(
            {str(k): [fmean(read((k, i, task)) for task in scenes) for i in range(count)] for k in POPS}
        )

    headers = next(iter(data["revisit"].values())).keys()
    totals = {who: {item: measure(who, item) for item in headers} for who in data}
    comparisons = {}
    gates = {}
    for name in data:
        if name == "revisit":
            continue
        row = {key: measure("revisit", key, name) for key in headers}
        row["family"] = {task: measure("revisit", "earned", name, (task,)) for task in SCENES}
        comparisons[name] = row
        a = row["earned"]
        if name != "no-clock":
            gates[name] = {
                "margin": a["mean"] >= 0.5,
                "lower": a["floor"] > 0,
                "replication": min(a["cohorts"].values()) > 0,
                "after_improvement": row["post_changed"]["mean"] > 0,
                "stable": row["stable"]["floor"] > -1,
                "after_stable": row["post_stable"]["floor"] > -1,
            }
    families = {
        task: {who: {field: measure(who, field, scenes=(task,))["mean"] for field in headers} for who in data}
        for task in SCENES
    }
    passed = {name: all(result.values()) for name, result in gates.items()}
    fast = not practice and all(passed[name] for name in BOOKS)
    return {
        "source": lock(),
        "practice": practice,
        "decisions_per_actor": count * len(POPS) * 2 * H * len(SCENES),
        "scores": totals,
        "differences": comparisons,
        "families": families,
        "criteria": gates,
        "simple_passed": fast,
        "passed": fast and passed.get("installed", False),
    }


def display(result):
    print("Transfer rehearsal only" if result["practice"] else "Transfer qualification")
    print("Paid choices per actor:", result["decisions_per_actor"])
    print("              both  K=3    K=4   steady changed   failed conditions")
    for actor, s in sorted(result["scores"].items(), key=lambda item: -item[1]["earned"]["mean"]):
        failures = [k for k, v in result["criteria"].get(actor, {}).items() if not v]
        print(
            f"{actor:12}",
            *(
                f"{x:6.2f}"
                for x in (
                    s["earned"]["mean"],
                    *s["earned"]["cohorts"].values(),
                    s["stable"]["mean"],
                    s["changed"]["mean"],
                )
            ),
            " ",
            ", ".join(failures),
        )
    print("Losses (revisit minus competitor, lifetime rewards / 100):")
    for task in SCENES:
        losses = {
            who: s["family"][task]["mean"]
            for who, s in result["differences"].items()
            if who != "no-clock" and s["family"][task]["mean"] < 0
        }
        if losses:
            print(" ", task, ", ".join(f"{name} {value:.3f}" for name, value in losses.items()))
    if not result["practice"]:
        print("Simple controls:", "passed" if result["simple_passed"] else "not passed")
        print(
            "Standard controller:",
            "not run"
            if "installed" not in result["criteria"]
            else "passed"
            if result["passed"]
            else "not passed",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--run", action="store_true", help="Collect any missing bundles; otherwise verify the ledger."
    )
    parser.add_argument("--practice", action="store_true", help="Smaller, disjoint unscored rehearsal.")
    parser.add_argument(
        "--installed",
        action="store_true",
        help="Include the default controller only after passing the simple comparison.",
    )
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 10))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    data = collect(args.folder, SIMPLE, args.run, args.jobs, args.practice)
    report = analyze(data, practice=args.practice)
    if args.installed:
        if not (report["simple_passed"] or args.practice):
            parser.error("Simple comparison failed; do not run the expensive stage.")
        data.update(collect(args.folder, ("installed",), args.run, args.jobs, args.practice))
        report = analyze(data, practice=args.practice)
    if args.json:
        print(canonical(report).decode())
    else:
        display(report)


if __name__ == "__main__":
    main()
