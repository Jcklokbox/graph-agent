"""What is the cheapest explanation of a transfer result?

One policy at a time; no extra information for a controller. The last,
deliberately privileged book relay is a deterministic calculation by
the scorer from paid observations. It never serves as a learner.
"""

import gzip
import json
import os
from itertools import product
from pathlib import Path
from unittest.mock import patch

from graph_agent.routes import ContextAgent

from context import confirm, cross, table
from context.run import identify
from occasion import relay
from occasion.study import canonical

PANEL = "checks:context:reduction:1"
EXTRA = (Path(cross.__file__), Path(confirm.__file__), *confirm.EXTRA)
ROSTER = {k: k for k in ("no_exchange", "single", "notebook")}
COUNT, SAMPLE = cross.COUNT, cross.SAMPLE


def play(i, make=None, saved=None):
    if (make is None) == (saved is None):
        raise ValueError("Choose a factory or receipts")
    name, receipts = (make, None) if saved is None else saved
    if name not in ROSTER:
        raise ValueError("Unexpected challenger")
    factory = table.Notebook if name == "notebook" else ContextAgent
    with patch.dict(cross.AGENTS, candidate=factory), confirm.intervention(name):
        ticket, (_, score), turns = cross.play(i, make="candidate" if make else None, saved=receipts)
    if ticket[0] != "candidate":
        raise ValueError("Wrong scoring slot")
    return [name, ticket], (name, score), turns


def previous():
    """Never infer these numbers from a published mean or an earlier cohort."""
    folder = Path(os.environ["GRAPH_TRANSFER"])
    reference = json.loads((folder / "report.json").read_bytes())
    _, source = identify("cross")
    if reference["source"] != source or reference["sessions"] != COUNT * len(cross.ROSTER):
        raise ValueError("Incompatible transfer study")
    rows = {}
    for i, method in product(range(COUNT), cross.ROSTER):
        raw = (folder / f"{i:04d}-{method}.gz").read_bytes()
        tag, tape, _ = json.loads(gzip.decompress(raw))
        if tag != [source, i, method] or tape[0] != method:
            raise ValueError("Unmatched transfer receipt")
        rows[method, i] = cross.play(i, saved=tape)[1]
    result = cross.tally(rows)
    if canonical(result) != canonical({k: reference[k] for k in result}):
        raise ValueError("Transfer report changed")
    return rows, result


def compare(name, extra, original, baseline):
    def challenger(i):
        if name != "book_relay":
            return extra[name, i][1]
        tables = original["books", i][1]
        notebook = extra["notebook", i][1]
        return {k: notebook[k] if k in relay.DYNAMIC else v for k, v in tables.items()}

    def substitute(slot):
        replacement = {(slot, i): (slot, challenger(i)) for i in range(COUNT)}
        return cross.tally({**original, **replacement})

    # Exactly the 13 old gates, only the candidate slot is changed.
    own = substitute("candidate")
    # Use the independent reference slot *only* for the paired subtraction.
    pair = substitute("supported")
    levels = {group: d["candidate"] for group, d in own["scores"].items()}
    diff = {group: d["supported"] for group, d in pair["difference"].items()}
    for group, measures in levels.items():
        for key, estimate in measures.items():
            earned = baseline["scores"][group]["candidate"][key]["mean"]
            if abs(earned - estimate["mean"] - diff[group][key]["mean"]) > 1e-10:
                raise ValueError("Inconsistent subtraction")
    return own["tests"], levels, diff


def tally(rows):
    if set(rows) != set(product(ROSTER, range(COUNT))) or any(rows[k][0] != k[0] for k in rows):
        raise ValueError("Incomplete reduction study")
    original, baseline = previous()
    tests, scores, difference, conditions = {}, {}, {}, {}
    for name in (*ROSTER, "book_relay"):
        checks, scores[name], difference[name] = compare(name, rows, original, baseline)
        conditions[name] = checks
        gain = difference[name]["all"]["earned"]
        tests["gain:" + name] = gain["range2"][0] > 0
        if name in ("no_exchange", "single"):
            tests["material:" + name] = gain["range2"][0] > 0 and gain["mean"] >= 0.25
    return {
        "tests": tests,
        "passed": all(tests.values()),
        "scores": scores,
        "difference": difference,
        "conditions": conditions,
    }
