"""Measure regression outside the new mirrors; no domain hints to a learner.

Field Panel 1.0 uses the original evaluator verbatim including nulls,
split counters, signs and multiple-testing adjustment. The relay of
three notebooks is intentionally told which of the three older panels
it faces. No other actor receives this concession.
"""
from functools import partial
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from field_panel import metrics, worlds
from field_panel.controls import TwoStep
from field_panel.report import inspect
from journey import town
from occasion import relay
from revisit import lives

ROOT = Path(__file__).resolve().parents[1]
PRODUCT = "e79d3f2b7fa5059840c8089a6fb5a20ace7890f6"
CLOSURE = {
    "agent.py": "8f8adfc933ee837172a217817e5f7e48526ff81ab8c22366e0c9604f55411d8d",
    "decision.py": "44ad69c2b80556d86f0b4d7ad70b9640e1d6cff4d51a23e5f785235be55a6435",
    "information.py": "066e13a67ff46eed899007cf7d917cd6355d952be37cfdda851b24b52396f651",
    "partitions.py": "cbee08477fc71f99ce829183e956eede461da068535b004f46adb3cb18b81bd3",
    "planning.py": "b4de813d239941e3cf047bc647cad5935d71effc6b8a1974272e5acaafc18061",
    "reward.py": "d4251af6b7618391b22943d114af763d5310fa0f27394af44fe47412e117ff0a",
    "sensory/__init__.py": "b1e3fe303fb0b48d4807fc637cf221b3034738f2d5f756e4ec5b87bd349ae537",
    "sensory/decompose.py": "6f9e40c1692c277074be0adc57e38eda567d24cd0e6a0bcabfe742a6f17d7278",
    "sensory/discovery.py": "6be25b5e3be91faaf0be92973f761b23adb7b7139224831eb6650fee15c07f9d",
    "sensory/kernels.py": "ad45ffc68b82a1988fc1ce320afa8516f7f46ca70598d6f9d78337f23182a428",
    "sensory/online_hmm.py": "b3e2a7333bf46fcfe4c090882c7e6cee2d2ab4d6d7918d8dcd36be6113240cbb",
    "sensory/projection.py": "c52ca7982b21897dd5761a7de14d8ec0bf6ee7b1db97734922eff2b0265a6246",
    "world.py": "c185848c6d0399ff472802a219de1e049edc79443233d076024b0ae390044d51"
}
RELEASE = ROOT / "field_panel/data/first/summary.json"
FAMILIES = ("all", *relay.GROUPS)
MEASURES = ("earned","expected","stable","post_stable","post_changed")
CALENDAR = tuple(f"{name}.{metric}" for name in FAMILIES for metric in MEASURES)
TOPLINE = ("earned","expected",*worlds.TASKS)


def product():
    """The implementing modules, not the package wrapper, are byte-identical."""
    base = ROOT / "development/graph_agent"
    for filename,digest in CLOSURE.items():
        if sha256((base/filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Product implementation drift: {filename}")
    from graph_agent import Agent
    from graph_agent.agent import Agent as entry
    if Agent is not entry:
        raise ValueError("Wrong default entry")
    return Agent


def aggregate(rows):
    if set(rows) != {t for tasks in relay.GROUPS.values() for t in tasks}:
        raise ValueError("Missing or repeated task")
    result = {}
    for metric in MEASURES:
        def score(group):
            return fmean(rows[t][metric] for t in relay.GROUPS[group])

        totals = score("original"), fmean(score(k) for k in town.GROUPS), score("lamp")
        result["all."+metric] = fmean(totals)
        for group in relay.GROUPS:
            result[group+"."+metric] = score(group)
    for t,row in rows.items():
        result["task."+t] = row["earned"]
    return result


class Yard:
    """Choose one evaluator. This class never enters the learning package."""
    law = "open"
    probe_cpu = 0.
    probes = ()

    def __init__(self, namespace, area, i, task, law):
        self.namespace = namespace
        self.area, self.i, self.task = area, i, task
        if task not in ("field","relay") or law != "open":
            raise ValueError("Expected an open replay")
        self.details = []

    def external(self, name, roster, saved=None):
        factory = roster.get(name)
        if name == "main" and saved is None:
            factory = product()
        elif name not in ("main","two","books") and factory is None:
            raise ValueError("Unknown learner")

        if self.task == "field":
            if name == "books":
                raise ValueError("No chosen comparison for this panel")
            if saved is None:
                build = TwoStep if name == "two" else partial(factory,4,2,3)
                saved = worlds.bundle(self.namespace,self.i,name,build)
            z = inspect(saved,self.namespace,self.i,name)
            steps = len(z)*worlds.HORIZON
            row = {t: 100*z[t,"live"]["hit"]/z[t,"live"]["total"] for t in worlds.TASKS}
            row.update(earned=100*sum(r["rewards"].count("1") for r in z.values())/steps,
                       expected=100*sum(r["expected"] for r in z.values())/steps)
        else:
            if name == "two":
                raise ValueError("TwoStep only accepts two commands")
            if self.namespace != "open:relay-260" or self.i not in (260,261):
                raise ValueError("Use the exposed reference calendars")
            with patch.dict(relay.METHODS, {name:factory}), patch.object(lives,"N",280):
                saved, series, steps = relay.bundles(self.area,self.i,name,saved)
            row = aggregate(series)
        row["turns"] = steps
        return dict(tapes=saved,score=row,probes=[],extra={})


def full_release(root, plan, key):
    """Report all registered decisions, not a surrogate average of live accuracy."""
    released = json.loads(RELEASE.read_bytes())["actors"]
    output = {}
    for name in plan["methods"]:
        blocks = []
        for j in range(worlds.BUNDLES):
            path = root / f"set-{j}-field-open-{name}.json.gz"
            header, data = json.loads(gzip.decompress(path.read_bytes()))
            if header != [key,"set",j,"field","open",name]:
                raise ValueError("Wrong study")
            blocks.append(inspect(data["tapes"],plan["namespace"],j,name))
        summary = metrics.summary(blocks)
        if plan["namespace"] == "first" and name in ("main","two"):
            for k,v in summary.items():
                if json.loads(json.dumps(v)) != released[name][k]:
                    raise ValueError(f"{name}: historical mismatch on {k}")
        output[name] = summary
    return output
