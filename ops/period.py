"""One checked launch path for open experiments. Not a scheduler or a security boundary."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
from time import time

from field_panel import watch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "https://github.com/Jcklokbox/graph-agent.git"
MANIFEST = ROOT / "ops/period.json"


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args], timeout=30).decode().strip()


def utc(value):
    parsed = datetime.fromisoformat(value)
    if not value.endswith("Z") or parsed.tzinfo != UTC:
        raise ValueError(f"Expected UTC with Z: {value}")
    return parsed.timestamp()


def outcome(ticket):
    """Distinguish a timely answer from a missed review, not a measure of its quality."""
    if ticket["status"] in ("reserved", "open", "missed"):
        return ticket["status"]
    ready, answered, spent = (utc(ticket[k]) for k in ("ready", "answered", "next_spend"))
    if not ready <= min(answered, spent):
        raise ValueError("Answer/spend before the review packet")
    if type(ticket.get("complete")) is not bool:
        raise ValueError("Declare whether the response covered the question")
    if not ticket["complete"]:
        return "incomplete"
    if answered - ready > 720:
        return "over-budget"
    return "early" if answered < spent else "late"


def check_draw(block, ticket):
    digest = ticket["digest"]
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid review commitment")
    if ticket["status"] in ("reserved", "open"):
        return
    if ticket["status"] == "missed":
        if not ticket.get("reason"):
            raise ValueError("Record why the draw is unavailable")
        if "nonce" not in ticket:
            return
    j, nonce = ticket["slot"], ticket["nonce"]
    msg = f"ga-20261214-v1/{block}/5/20/{j}/{nonce}".encode("ascii")
    if type(j) is not int or j not in range(1, 6) or not re.fullmatch("[a-f0-9]{32}", nonce) or sha256(msg).hexdigest() != digest:
        raise ValueError("This is not the committed review")
    if outcome(ticket) != ticket["status"]:
        raise ValueError("Incorrect review status")


def budget(p, until, now):
    if p["state"] != "active" or p["exposure"] != "open-only" or until != p["until"]:
        raise ValueError("Stop: closed, changed deadline or missing open-only permission")
    if any(type(p[k]) is not int or p[k] < 1 for k in ("reserve_seconds", "save_seconds")) or now < utc(p["start"]):
        raise ValueError("Invalid clock, reserve or checkpoint interval")
    left = utc(until) - p["reserve_seconds"] - now
    if left <= 0:
        raise ValueError("Closure reserve or deadline reached; no new run")
    return left


def validate_reviews(p, now):
    if set(p["review"]) != set(p["blocks"]) or not p["blocks"] or len(set(p["blocks"])) != len(p["blocks"]):
        raise ValueError("Missing review state; do not infer coverage")
    for block, ticket in p["review"].items():
        check_draw(block, ticket)
        if ticket["status"] == "reserved":
            if now >= utc(p["until"]):
                print(block, "unresolved at deadline; not covered")
            continue
        if ticket["status"] == "missed":
            continue
        start = utc(ticket["start"])
        if not utc(p["start"]) <= start < utc(p["until"]):
            raise ValueError("Review block outside mandate")
        if ticket["status"] == "open":
            if now >= start + 6000:
                print(block, "overdue; do not infer timely review")
            continue
        boundary = start + (ticket["slot"] - 1) * 1200
        if not boundary <= utc(ticket["ready"]) or max(utc(ticket[k]) for k in ("next_spend","answered")) > min(now, utc(p["until"])):
            raise ValueError("Review outside the authorized interval or before its selected slot")
        marker = f"### Review {block} · {ticket['status']}"
        if (ROOT / p["record"]).read_text().splitlines().count(marker) != 1:
            raise ValueError("No unique matching review entry in the active record")


def check_commitments(p, head):
    """Use history as a second witness, not a substitute for the outside reviewer."""
    origin = p.get("review_anchor")
    if not origin and all(t["status"] == "reserved" for t in p["review"].values()):
        return
    if not re.fullmatch("[a-f0-9]{40}", origin or "") or git("merge-base", head, origin) != origin:
        raise ValueError("No independent copy of the review registration in history")
    saved = json.loads(git("show", f"{origin}:ops/period.json"))
    if saved["id"] != p["id"] or saved["blocks"] != p["blocks"] or any(
        saved["review"][k]["digest"] != item["digest"] for k, item in p["review"].items()
    ):
        raise ValueError("Review selection commitments changed")


def inspect(p, check_remote):
    state = (ROOT / "STATE.md").read_text()
    record = (ROOT / p["record"]).resolve()
    if (not record.is_relative_to(ROOT) or not record.is_file() or "](ops/period.json)" not in state
            or f"]({p['record']})" not in state or Path(p["record"]).is_absolute()):
        raise ValueError("Broken handoff pointer")
    head = git("rev-parse", "HEAD")
    if git("branch", "--show-current") != p["branch"] or not re.fullmatch(r"research/[a-z0-9-]+", p["branch"]):
        raise ValueError("Wrong research branch")
    for k in ("id", "anchor", "product"):
        if not re.fullmatch("[a-z0-9-]+" if k == "id" else "[a-f0-9]{40}", p[k]):
            raise ValueError(f"Bad {k}")
    validate_reviews(p, time())
    print(f"{p['id']} • {p['state']} • {p['exposure']} • due {p['until']} • {p['record']}")
    print("Ordinary reviews:", {b: outcome(r) for b, r in p["review"].items()})
    print(f"HEAD {head} • remote unchecked" if not check_remote else f"HEAD {head}")
    if check_remote:
        ref = f"refs/heads/{p['branch']}"
        if git("ls-remote", "--refs", UPSTREAM, ref).split() != [head, ref]:
            raise ValueError("Stale, absent or divergent remote: reconcile first")
        print("Remote tip matched at check time")
    for k in ("anchor", "product"):
        if git("merge-base", head, p[k]) != p[k]:
            raise ValueError("Research or product anchor not in history; use a full checkout")
    check_commitments(p, head)
    dirty = git("status", "--porcelain", "--untracked-files=normal")
    elapsed = time() - int(git("show", "-s", "--format=%ct", "HEAD"))
    if dirty:
        print("CHECKPOINT DUE" if elapsed >= p["save_seconds"] else "Unsaved edits", f"(tip age {elapsed:.0f}s)")
    return head, dirty


def check_attempts(folder):
    """Check execution records independently of the scientific outputs."""
    plan = watch.read(folder / "plan.json")
    for n, place in enumerate(sorted(folder.glob("job-*")), 1):
        if place.name != f"job-{n:04d}":
            raise ValueError("Missing earlier attempt")
        request = watch.read(place / "start.json")
        end = watch.read(place / "end.json")
        if request["plan"] != watch.digest(plan):
            raise ValueError("Mismatched clock")
        if end["status"] not in {"failed","ok","timeout","cancelled"} or (end["status"] == "ok") != (end["code"] == 0):
            raise ValueError("Unresolved earlier attempt")
        if abs(end["end_s"] - request["start_s"] - end["wall_s"]) > 1e-6 or end["wall_s"] < 0:
            raise ValueError("Impossible timing")


def launch(p, head, until, stage, seconds, command):
    """Only for trusted Python studies. Snapshot protects against edits elsewhere."""
    budget(p, until, time())
    if not re.fullmatch("[a-z][a-z0-9-]{0,60}", stage) or seconds <= 0:
        raise ValueError("Invalid stage or duration")
    if not command or not re.fullmatch(r"transfer\.[a-z_]+", command[0]):
        raise ValueError("Name an approved open study module, not a shell command")
    if git("rev-parse", "HEAD") != head or git("status", "--porcelain"):
        raise ValueError("Use the externally verified, clean version")
    if git("show", f"{head}:ops/period.json") != MANIFEST.read_text().strip():
        raise ValueError("Manifest drift")
    folder = ROOT / ".run" / p["id"]
    if not folder.exists():
        watch.begin(folder, budget(p, until, time()), None)
    check_attempts(folder)
    with tempfile.TemporaryDirectory(prefix="ga-study-") as target:
        raw = subprocess.check_output(["git", "-C", ROOT, "archive", head])
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            archive.extractall(target, filter="data")
        os.chdir(target)
        os.environ.update(PYTHONPATH="development:.", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
                          OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1",
                          GA_OUTPUT=str(folder / "data"), GA_COMMIT=head)
        cmd = [sys.executable, "-B", "-m", *command]
        try:
            cap = min(seconds, budget(p, until, time()))
            return watch.run(folder, f"{stage}@{head}", cap, cmd)
        finally:
            os.chdir(ROOT)


def main():
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    view = sub.add_parser("status")
    view.add_argument("--remote", action="store_true", help="read the live repository, not a local tracking ref")
    run = sub.add_parser("run")
    run.add_argument("--until", required=True, help="authoritative deadline from outside the checkout")
    run.add_argument("--stage", required=True)
    run.add_argument("--seconds", type=int, required=True)
    run.add_argument("command", nargs="+")
    a = cli.parse_args()
    try:
        p = json.loads(MANIFEST.read_bytes())
        head, dirty = inspect(p, a.action == "run" or a.remote)
        if a.action == "run":
            if dirty:
                raise ValueError("Save the intended changes before dispatch")
            return launch(p, head, a.until, a.stage, a.seconds, a.command)
        if (ROOT / ".run" / p["id"]).exists():
            watch.status(ROOT / ".run" / p["id"])
            check_attempts(ROOT / ".run" / p["id"])
        else:
            print("No clock on this machine; prior work is not erased")
        if p["state"] == "closed":
            print("Closed period. New work requires a new external mandate.")
            return 0
        print(f"Dispatch remaining by wall clock: {budget(p, p['until'], time()):.0f}s (subject to mandate)")
    except (OSError, KeyError, ValueError, TypeError, subprocess.SubprocessError) as err:
        cli.error(str(err))


if __name__ == "__main__":
    sys.exit(main())
