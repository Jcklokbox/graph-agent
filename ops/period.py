"""One checked launch path for open experiments. Not a scheduler or a security boundary."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256
import io
import fcntl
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
    # A transport timeout is not evidence that the remote branch is stale.
    cap = 60 if args[0] in ("ls-remote","fetch") else 30
    return subprocess.check_output(["git", "-C", ROOT, *args], timeout=cap).decode().strip()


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


def time_left(p, until, now):
    if p["state"] != "active" or p["exposure"] != "open-only" or until != p["until"]:
        raise ValueError("Stop: closed, changed deadline or missing open-only permission")
    if any(type(p[k]) is not int or p[k] < 1 for k in ("reserve_seconds", "save_seconds")) or now < utc(p["start"]):
        raise ValueError("Invalid clock, reserve or checkpoint interval")
    left = utc(until) - now
    if left <= 0:
        raise ValueError("The external mandate has expired")
    return left


def budget(p, until, now):
    left = time_left(p, until, now) - p["reserve_seconds"]
    if left <= 0:
        raise ValueError("Closure reserve or deadline reached; no new run")
    return left


def validate_reviews(p, now):
    if p.get("protocol")==2:
        from ops.renew import bounds
        return bounds(p, ROOT, now, utc, outcome)
    if "protocol" in p:
        raise ValueError("Unknown period protocol")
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
    if p.get("protocol")==2:
        from ops.renew import check
        return check(p, head, git)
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


def follow_publication(branch, parent, published):
    """A confirmed connector publication, not a supplied assertion of freshness.

    Read one live branch by an ordinary fetch, not the stale tracking ref.
    Only move the LOCAL branch across the one verified parent-to-child edge.
    Never touch the index, worktree or remote ref to repair a mismatch.
    """
    if not re.fullmatch("[a-f0-9]{40}", published) or not re.fullmatch("research/[a-z0-9-]+", branch):
        raise ValueError("Expected a full SHA and a research branch")
    if git("branch","--show-current")!=branch or git("rev-parse","HEAD")!=parent:
        raise ValueError("Local branch changed")
    if git("diff","--name-only") or git("ls-files","--others","--exclude-standard"):
        raise ValueError("Unstaged or untracked files: review instead of adopting")
    ref=f"refs/heads/{branch}"
    git("fetch","--no-tags","--no-recurse-submodules",UPSTREAM,ref)
    if git("rev-parse","--verify","FETCH_HEAD")!=published:
        raise ValueError("Remote tip does not match the publication")
    if git("rev-list","--parents","-n1",published).split()!=[published,parent]:
        raise ValueError("Not a single-owner direct child")
    if git("write-tree")!=git("rev-parse",published+"^{tree}"):
        raise ValueError("The entire staged tree must match the remote publication")
    git("update-ref",ref,published,parent)
    if git("branch","--show-current")!=branch or git("rev-parse","HEAD")!=published:
        raise ValueError("Reconcile local state before dispatch")
    print('Publication verified via fetch:', published, datetime.now(UTC).isoformat())
    return published


def inspect(p, check_remote, published=None):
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
    if published is not None:
        if not check_remote:
            raise ValueError("Live check required for adoption")
        head=follow_publication(p["branch"],head,published)
    print(f"{p['id']} • {p['state']} • {p['exposure']} • due {p['until']} • {p['record']}")
    print("Ordinary reviews:", {b: r["status"] for b, r in p["review"].items()})
    print(f"HEAD {head} • remote unchecked" if not check_remote else f"HEAD {head}")
    if check_remote:
        ref = f"refs/heads/{p['branch']}"
        if published is None and git("ls-remote", "--refs", UPSTREAM, ref).split() != [head, ref]:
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


ZERO = {"number": 0, "sha": "0"*64}


def reconcile(folder, sealed, start, witness):
    """Retire an interrupted tail, not an active, corrupt or completed attempt.

    The outside witness is required; its truth is not machine-verifiable.
    The same local clock and lock must survive. Never synthesize an end.
    """
    with (folder / "plan.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        clock = watch.read(folder / "plan.json")
        if watch.boot() != clock["boot"]:
            raise ValueError("Wrong host or boot")
        jobs = sorted(folder.glob("job-*"))
        if not jobs:
            raise ValueError("No attempt")
        last = jobs[-1]
        if (last / "end.json").exists() or (last / "lost.json").exists():
            raise ValueError("Attempt already closed")
        record = dict(status="interrupted", request=start, witness=witness,
                      noticed_s=watch.now()-clock["start"])
        expected = check_attempts(folder, sealed, pending=(last,record))
        watch.save(last / "lost.json", record)
        if check_attempts(folder, sealed) != expected:
            raise ValueError("Clock changed while reconciling")
        print(last.name, "retired without an end; runtime and outcome unknown.", expected)


def result(place, request, pending):
    if (place / "lost.json").exists() or pending and pending[0] == place:
        record = pending[1] if pending and pending[0] == place else watch.read(place / "lost.json")
        if ((place / "end.json").exists() or record.get("status") != "interrupted"
                or record.get("request") != watch.digest(request)
                or not re.fullmatch("[a-f0-9]{64}", record.get("witness",""))
                or not request["start_s"] <= record["noticed_s"] < float("inf")):
            raise ValueError("Invalid or conflicting interruption")
        return record
    end = watch.read(place / "end.json")
    if end["status"] not in {"failed","ok","timeout","cancelled"} or (end["status"] == "ok") != (end["code"] == 0):
        raise ValueError("Unresolved earlier attempt")
    if not abs(end["end_s"] - request["start_s"] - end["wall_s"]) <= 1e-6 or end["wall_s"] < 0:
        raise ValueError("Impossible timing")
    return end


def check_attempts(folder, sealed=ZERO, pending=None, observed=None):
    """Check execution records independently of the scientific outputs."""
    plan = watch.read(folder / "plan.json")
    prior = folder / "after.json"
    tip = watch.read(prior) if prior.exists() else ZERO
    found = tip == sealed
    for n, place in enumerate(sorted(folder.glob("job-*")), 1):
        if place.name != f"job-{n:04d}":
            raise ValueError("Missing earlier attempt")
        request = watch.read(place / "start.json")
        if request["plan"] != watch.digest(plan):
            raise ValueError("Mismatched clock")
        end = result(place, request, pending)
        if observed is not None:
            observed.append((place.name, request, end))
        tip = dict(number=tip["number"]+1, sha=watch.digest([tip, request, end]))
        found |= tip == sealed
    if not found:
        raise ValueError("Local attempts do not extend the saved receipt; reconcile before dispatch")
    return tip


def summary(folder, sealed, verbose=False):
    """Show a short, verified clock view. Absence of an end is not success."""
    from collections import Counter
    rows = []
    try:
        tip = check_attempts(folder, sealed, observed=rows)
    except FileNotFoundError as err:
        path = Path(err.filename) if err.filename else None
        if not path or path.name != "end.json":
            raise
        raise ValueError(f"{path.parent.name}: open or interrupted; do not start a duplicate. "
                         "Check the lock, processes, remote ref and coordinator before reconciliation.") from None
    plan = watch.read(folder / "plan.json")
    if watch.boot() == plan["boot"]:
        print(f"Local clock remaining: {watch.remaining(plan):.1f}s")
    else:
        print("Boot mismatch: clock cannot establish permission to continue")
    if rows:
        tally = Counter(r["status"] for _, _, r in rows)
        wall = sum(r.get("wall_s", 0.) for _, _, r in rows)
        cpu = sum(r.get("cpu_s") or 0. for _, _, r in rows)
        print("Local attempts:", dict(tally), f"| recorded {wall:.2f}s wall, {cpu:.2f}s child CPU")
        for name, start, end in (rows if verbose else rows[-1:]):
            print(name, start.get("stage","unknown"), end["status"])
        lost = [n for n, _, r in rows if r["status"] == "interrupted"]
        if lost:
            print("Retired without an end; unknown outcome and runtime:", ", ".join(lost))
    return tip


def checkpoint(p,study=None,head=None):
    """Call only between jobs; the manifest must still be committed and read back."""
    folder = ROOT / ".run" / p["id"]
    p["settled"] = check_attempts(folder, p.get("settled", ZERO))
    if study is not None:
        from ops.receipt import capture
        capture(folder, ROOT/"transfer/results", study, head)
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(p, indent=2)+"\n")
    tmp.replace(MANIFEST)
    print("Local only; include ops/period.json in the next verified checkpoint:", p["settled"])


def resume(folder, p, until, after):
    sealed = p.get("settled", ZERO)
    if not folder.exists():
        if after != sealed["number"]:
            raise ValueError("No machine clock: reconcile externally; only then use --after with last settled number")
        watch.begin(folder, budget(p, until, time()), None)
        watch.save(folder / "after.json", sealed)
    elif after is not None:
        raise ValueError("Machine clock exists; never reinitialize it")
    return check_attempts(folder, sealed)


def launch(p, head, until, stage, seconds, command, after=None):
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
    resume(folder, p, until, after)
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
    view.add_argument("--verbose", action="store_true", help="show individual attempts as well")
    save = sub.add_parser("checkpoint", help="bind the known receipt prefix in the local manifest before saving")
    save.add_argument("--study", help="also verify and collect a new checked study before editing sources")
    loss = sub.add_parser("reconcile", help="retire an externally verified interrupted last attempt")
    loss.add_argument("--until", required=True)
    loss.add_argument("--start", required=True, help="exact checksum of that request")
    loss.add_argument("--witness", required=True, help="SHA-256 of the external reconciliation record")
    run = sub.add_parser("run")
    run.add_argument("--after", type=int, help="first launch on this machine only; confirm outside this checkout")
    run.add_argument("--until", required=True, help="authoritative deadline from outside the checkout")
    run.add_argument("--published", help="fetch one confirmed publication; fast-forward an exact staged parent")
    run.add_argument("--stage", required=True)
    run.add_argument("--seconds", type=int, required=True)
    run.add_argument("command", nargs="+")
    a = cli.parse_args()
    try:
        p = json.loads(MANIFEST.read_bytes())
        published=getattr(a,"published",None)
        if published is not None:
            budget(p,a.until,time())
        head, dirty = inspect(p, a.action in ("run","reconcile") or getattr(a,"remote",False),published)
        if a.action == "reconcile":
            if dirty:
                raise ValueError("Save the intended changes before reconciliation")
            time_left(p,a.until,time())
            reconcile(ROOT / ".run" / p["id"], p.get("settled",ZERO), a.start, a.witness)
            return 0
        if a.action == "run":
            if dirty:
                raise ValueError("Save the intended changes before dispatch")
            return launch(p, head, a.until, a.stage, a.seconds, a.command, a.after)
        if a.action == "checkpoint":
            checkpoint(p,a.study,head)
            return 0
        print("Last saved execution prefix in this checkout:", p.get("settled", ZERO))
        if (ROOT / ".run" / p["id"]).exists():
            folder = ROOT / ".run" / p["id"]
            local = summary(folder, p.get("settled", ZERO), a.verbose)
            print("Local:",local)
            if local != p.get("settled",ZERO):
                print("CHECKPOINT DUE: unsealed local attempts, even if Git is clean")
        else:
            print("No clock on this machine; prior work is not erased")
        if p["state"] == "closed":
            print("Closed period. New work requires a new external mandate.")
            return 0
        left = time_left(p, p["until"], time()) - p["reserve_seconds"]
        if left <= 0:
            print("Closure reserve: no new run. Reconcile outstanding attempts before expiry.")
        else:
            print(f"Dispatch remaining by wall clock: {left:.0f}s (subject to mandate)")
    except (OSError, KeyError, ValueError, TypeError, subprocess.SubprocessError) as err:
        cli.error(str(err))


if __name__ == "__main__":
    sys.exit(main())
