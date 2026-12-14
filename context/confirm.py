"""Confirm one shipping policy on new calendars, using both earlier scorers.

Methods see only their own binary stream and one bill per step. The scorer
uses the previous unaltered gates. Decode its submission alias before
writing the result. Isolated controls use the same path under one change.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from graph_agent import _bills, routes

from context import share, turn
from context.sweep import counts

PANEL = "checks:context:confirm:2"
EXTRA = tuple(Path(m.__file__) for m in (routes, _bills, share, turn, turn.peer)) + (
    Path(__file__).with_name("sweep.py"),
)
REGISTERED = {n: turn.ROSTER[n] for n in ("meter", "linked", "supported", "notebook", "prefix")}
CONTROLS = ("ungated", "no_exchange", "no_renewal", "no_pressure", "no_pool", "oldest", "gate", "single")
ROSTER = {n: n for n in ("candidate", *REGISTERED, *CONTROLS)}
COUNT = share.COUNT + turn.COUNT
SAMPLE = share.SAMPLE + tuple(share.COUNT + i for i in turn.SAMPLE)


def oldest(mark, scores=_bills.MarkQuote.scores.fget):
    """Reassign *positive* offers by age, keeping actual age debits unchanged."""
    promised = scores(mark)
    if sum(mark.eligible) < 2:
        return promised
    solo = tuple(
        x + d * (max(0.5, q) - 0.5) + age
        for x, d, q, age in zip(mark.local, mark.stale, mark.stationary, mark.allowance, strict=True)
    )
    arms = [j for j, ok in enumerate(mark.eligible) if ok]
    ages = sorted({mark.age[j] for j in arms}, reverse=True)
    awards = sorted((promised[j] - solo[j] for j in arms), reverse=True)
    if min(awards) < -1e-12:
        raise ValueError("Unexpected peer debit")
    if max(awards) == 0:
        return promised
    result = list(solo)
    for age in ages:
        group = [j for j in arms if mark.age[j] == age]
        amount = fmean(awards[: len(group)])
        del awards[: len(group)]
        for j in group:
            result[j] += amount
    if abs(sum(result) - sum(promised)) > 1e-10:
        raise ValueError("Different peer allowance")
    return tuple(result)


@contextmanager
def intervention(name):
    """Change one part in this Python worker, never an observation."""
    with ExitStack() as edits:
        if name == "ungated":
            edits.enter_context(patch.object(_bills, "adverse", lambda *_: True))
        if name == "no_exchange":
            edits.enter_context(patch.object(_bills, "adverse", lambda *_: False))
        if name == "no_pressure":
            edits.enter_context(patch.object(_bills, "warrant", lambda *_: 0.0))
        if name == "no_renewal":
            edits.enter_context(patch.object(_bills, "RenewingRow", _bills._Claim))
        if name in ("gate", "single"):
            edits.enter_context(patch.object(_bills.MarkQuote, "allowance", property(lambda q: q.age)))
        if name in ("gate", "no_pool"):
            original = _bills.Bill.quote

            def source(bill, *args):
                mark = original(bill, *args)
                price = mark.peer if name == "gate" else (0.5,) * len(mark.peer)
                return replace(mark, pooled=price)

            edits.enter_context(patch.object(_bills.Bill, "quote", source))
        if name == "oldest":
            edits.enter_context(patch.object(_bills.MarkQuote, "scores", property(oldest)))
        yield


def play(i, make=None, saved=None):
    if (make is None) == (saved is None):
        raise ValueError("Choose a factory or receipts")
    name, tape = (make, None) if saved is None else saved
    if name not in ROSTER:
        raise ValueError("Unknown method")
    if i < share.COUNT:
        panel, j, namespace = share, i, PANEL + ":one"
    else:
        panel, j, namespace = turn, i - share.COUNT, PANEL + ":two"
    factory = REGISTERED.get(name, routes.ContextAgent) if saved is None else None
    with intervention(name):
        tape, score, ticks = panel.play(j, make=factory, saved=tape, namespace=namespace)
    if panel is share:
        w = share.fixture(j, namespace)
        same = w.best[1 - w.affected]
        other = next(a for a in range(w.spec.actions) if a not in w.best)
        for case, target in (("shared", same), ("separate", other)):
            diag = counts(w, tape[0], target)
            score[case].update({"sweep_" + k: v for k, v in diag.items()})
    return [name, tape], (name, score), ticks


def alias(name):
    # The first experiment always called the submitted slot "meter".
    return {"candidate": "meter", "meter": "candidate"}.get(name, name)


def decode(obj):
    return {alias(k): decode(v) for k, v in obj.items()} if isinstance(obj, dict) else obj


def tally(rows):
    if set(rows) != set(product(ROSTER, range(COUNT))):
        raise ValueError("Unbalanced study")
    one, two = {}, {}
    for (name, i), (tag, row) in rows.items():
        if tag != name:
            raise ValueError("Switched method")
        if i < share.COUNT:
            one[alias(name), i] = row
        else:
            two[name, i - share.COUNT] = row
    with patch.object(share, "ROSTER", ROSTER):
        first = decode(share.tally(one))
    with patch.object(turn, "ROSTER", ROSTER):
        second = turn.tally(two)
    tests = {f"{k}:{n}": v for k, s in (("share", first), ("turn", second)) for n, v in s["tests"].items()}
    return {"share": first, "turn": second, "tests": tests, "passed": all(tests.values())}
