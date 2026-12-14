"""Run independent, restartable blocks. From repo root: python -m field_panel.run -h"""

import argparse
import ast
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib import import_module
from pathlib import Path

from field_panel.worlds import BUNDLES, bundle

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "field_panel"
FROZEN = "6ba39c831f35"
ACTORS = {
    "v60": ("agents.v60", "Agent"),
    "main": ("graph_agent", "Agent"),
    "effect": ("research.effect_agent", "EffectAgent"),
    "outcome": ("research.outcome_agent", "OutcomeAgent"),
    "renew": ("research.renew_agent", "RenewAgent"),
    "discount": ("field_panel.controls", "Discount"),
    "two": ("field_panel.controls", "TwoStep"),
    "coin": ("field_panel.controls", "Coin"),
}
SIMPLE = ("discount", "two", "coin")


def old_hash(root):
    # Mirror the pinned harness.snap.tree_hash independently of sys.path.
    h = sha256()
    for path, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in ("results", "__pycache__", ".pytest_cache"))
        for f in sorted(files):
            if f.endswith((".py", ".txt", ".json")):
                p = Path(path) / f
                h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:12]


def factory(key, freeze):
    root = freeze if key == "v60" else ROOT / "development"
    if key == "v60" and old_hash(root) != FROZEN:
        raise ValueError(f"Provide --freeze /path/to/old/development ({FROZEN}); no alias allowed")
    if key not in SIMPLE:
        sys.path.insert(0, str(root))
    module, name = ACTORS[key]
    cls = getattr(import_module(module), name)
    entry = Path(sys.modules[cls.__module__].__file__).resolve()
    if not entry.is_relative_to(PANEL if key in SIMPLE else root):
        raise ImportError("Unexpected source root")
    if key == "v60" and entry != root / "agents/v60.py":
        raise ImportError("Not the historical source")
    if key in ("v60", "main"):

        def build(seed):
            return cls(4, 2, 3, seed)
    elif key in SIMPLE:
        build = cls
    else:

        def build(seed):
            return cls(3, seed)

    return build, root, entry


def guard_counts(node):
    guards = [n.test for n in ast.walk(node) if isinstance(n, (ast.If, ast.IfExp))]

    def numeric(g):
        return any(
            isinstance(v, ast.Constant) and type(v.value) in (float, int) and abs(v.value) not in (0, 1)
            for v in ast.walk(g)
        )

    return len(guards), sum(numeric(g) for g in guards)


def inventory(key, root, entry):
    if key in SIMPLE:
        body = entry.read_bytes()
        block = ast.parse(body)
        included = {"Coin", ACTORS[key][1]}
        block.body = [n for n in block.body if isinstance(n, ast.ClassDef) and n.name in included]
        files = {"field_panel/controls.py": (sha256(body).hexdigest(), *guard_counts(block))}
    else:
        files = {}
        for m in list(sys.modules.values()):
            f = getattr(m, "__file__", None)
            if not f or not f.endswith(".py"):
                continue
            p = Path(f).resolve()
            if p.is_relative_to(root):
                data = p.read_bytes()
                if data.strip():
                    files[p.relative_to(root).as_posix()] = (
                        sha256(data).hexdigest(),
                        *guard_counts(ast.parse(data)),
                    )
    return {path: list(files[path]) for path in sorted(files)}


def identity(key, root, entry, cohort):
    return {
        "panel": "field-1.0",
        "cohort": cohort,
        "actor": key,
        "python": sys.version.split()[0],
        "protocol": sha256((PANEL / "PROTOCOL.md").read_bytes()).hexdigest(),
        "worlds": sha256((PANEL / "worlds.py").read_bytes()).hexdigest(),
        "sources": inventory(key, root, entry),
    }


def write_once(path, data):
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"Identity or result changed: {path.name}. Use a fresh output directory.")
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")
    temp.replace(path)


def worker(args):
    key, numbers = args.actors[0], args.part
    sys.argv = ["agent"]
    build, root, entry = factory(key, args.freeze.resolve())
    # Constructors and real choices import some additional local modules lazily.
    probe = build(0)
    probe.step((0, 0, 0, 0.5))
    probe.learn((0, 1, 1, 0))
    del probe
    meta = None
    for n in numbers:
        path = args.out / f"{key}-{n:02}.json"
        if path.exists():
            saved = json.loads(path.read_text())["identity"]
            if meta is None:
                meta = identity(key, root, entry, args.cohort)
                for filename, values in saved["sources"].items():
                    base = ROOT if key in SIMPLE else root
                    p = (base / filename).resolve()
                    if not p.is_relative_to(base) or p.suffix != ".py":
                        raise ValueError("Unsafe source list")
                    if sha256(p.read_bytes()).hexdigest() != values[0]:
                        raise ValueError(f"Changed source {filename}")
                if not set(meta["sources"]) <= set(saved["sources"]):
                    raise ValueError("Unexpected dependencies")
                meta["sources"] = saved["sources"]
            if saved != meta:
                raise ValueError("Incompatible checkpoint; use another folder")
            continue
        start = time.perf_counter()
        rows = bundle(args.cohort, n, key, build)
        if meta is None:
            meta = identity(key, root, entry, args.cohort)
        if meta["sources"] != inventory(key, root, entry):
            raise ValueError("Imported controller closure changed during execution")
        write_once(path, {"identity": meta, "bundle": n, "rows": rows})
        print(
            f"{time.strftime('%H:%M:%S', time.gmtime())} {key} {n} {time.perf_counter() - start:.1f}s",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, default=ROOT.parent / "frozen-v60" / "development")
    parser.add_argument("--actors", nargs="+", choices=list(ACTORS), default=list(ACTORS))
    parser.add_argument("--cohort", default="first")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--part", nargs="+", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.part:
        worker(args)
        return
    if len(set(args.actors)) != len(args.actors) or not 1 <= args.shards <= BUNDLES or args.workers < 1:
        parser.error("Use unique actors, positive workers and at most 12 shards")

    def launch(job):
        key, part = job
        indices = range(part, BUNDLES, args.shards)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1")
        cmd = [
            sys.executable,
            "-m",
            "field_panel.run",
            "--out",
            str(args.out.resolve()),
            "--freeze",
            str(args.freeze.resolve()),
            "--cohort",
            args.cohort,
            "--actors",
            key,
            "--part",
            *(str(i) for i in indices),
        ]
        subprocess.run(cmd, check=True, cwd=ROOT, env=env)

    jobs = [(a, i) for i in range(args.shards) for a in args.actors]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(launch, jobs))


if __name__ == "__main__":
    main()
