"""A Linux wall clock shared by sequential local commands. No scheduler."""

import fcntl
import json
import os
import resource
import signal
import subprocess
import time
from contextlib import suppress
from hashlib import sha256
from pathlib import Path


def now():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def boot():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def digest(data):
    return sha256(json.dumps(data, allow_nan=False, sort_keys=True).encode()).hexdigest()


def save(path, data):
    """Atomic replacement. Checksums catch accidental edits, not tampering."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({**data, "checksum": digest(data)}, indent=2) + "\n")
    temp.replace(path)


def read(path):
    data = json.loads(path.read_bytes())
    if data.pop("checksum", None) != digest(data):
        raise ValueError(f"{path} changed; start a new directory")
    return data


def begin(folder, seconds, rule):
    folder.mkdir(parents=True, exist_ok=False)
    plan = {"seconds": seconds, "rule": rule, "boot": boot(), "start": now(), "epoch": time.time()}
    save(folder / "plan.json", plan)


def remaining(plan):
    elapsed = max(now() - plan["start"], time.time() - plan["epoch"])
    return max(0.0, plan["seconds"] - elapsed)


def children_cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def interrupt(signum, frame):
    raise InterruptedError(signum)


def execute(command, limit, log, lock):
    """Own a process group. GNU timeout remains a backstop if this parent dies."""
    child = None
    original = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        # timeout without --foreground shares its own group with the command.
        left = limit - now()
        if left <= 0:
            return "timeout", 124
        child = subprocess.Popen(
            ["timeout", "--signal=KILL", f"{max(left, 1e-6):.9f}s", *command],
            pass_fds=(lock.fileno(),),
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, PYTHONUNBUFFERED="1"),
        )
        code = child.wait(timeout=max(0.0, limit - now()))
        if now() >= limit and code == -signal.SIGKILL:
            return "timeout", 124
        return ("ok" if code == 0 else "failed"), (code if code >= 0 else 128 - code)
    except subprocess.TimeoutExpired:
        return "timeout", 124
    except InterruptedError as exc:
        return "cancelled", 128 + exc.args[0]
    finally:
        if child is not None:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        for sig, previous in original.items():
            signal.signal(sig, previous)


def run(folder, stage, seconds, command, *, probe=False):
    """Serial attempts make stage durations additive even with parallel workers inside."""
    with (folder / "plan.json").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = read(folder / "plan.json")
        if plan["boot"] != boot():
            raise ValueError("Host restarted or changed; keep evidence, do not reset this run's clock")
        start = now()
        allowance = min(remaining(plan), seconds)
        if not allowance:
            raise ValueError("Session expired; no command started")
        place = folder / f"job-{1 + len(list(folder.glob('job-*'))):04d}"
        place.mkdir()
        if probe:
            command = [*command, str(place)]
        request = {
            "stage": stage,
            "start_s": start - plan["start"],
            "cap_s": allowance,
            "command": command,
            "probe": probe,
            "plan": digest(plan),
        }
        save(place / "start.json", request)
        cpu = children_cpu()
        with (place / "log.txt").open("wb") as out:
            status, code = execute(command, start + allowance, out, lock)
        end = now()
        cpu = children_cpu() - cpu if status in ("ok", "failed") else None
        if probe and status == "ok":
            if not (place / "decision.json").is_file():
                status, code = "incomplete", 1
            elif read(place / "decision.json")["verdict"] == "DROP":
                status, code = "drop", 3
        result = {
            "status": status,
            "code": code,
            "end_s": end - plan["start"],
            "wall_s": end - start,
            "cpu_s": cpu,
        }
        save(place / "end.json", result)
        print(f"{stage} {status} ({code}) {end - start:.3f}s | {place}/log.txt")
        if probe or code:
            with (place / "log.txt").open("rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 2048))
                tail = stream.read().decode(errors="replace").rstrip()
                print(tail.rsplit("Summary:\n", 1)[-1])
        return code


def status(folder):
    plan = read(folder / "plan.json")
    left = remaining(plan) if boot() == plan["boot"] else 0
    print(f"Budget {plan['seconds']:g}s | {left:.3f}s left")
    if plan["rule"]:
        rule = plan["rule"]
        print(
            f"{rule['cohort']}: {rule['candidate']} vs {', '.join(rule['against'])}; {rule['pairs']} bundles; "
            f"{rule['target']} +{rule['gain']:g}, controls incl. {rule['guard']} >= -{rule['loss']:g}"
        )
        if rule.get("skill_loss") is not None:
            print(f"Post-challenge skill loss limit {rule['skill_loss']:g}pp")
    wall = 0.0
    first = None
    for place in sorted(folder.glob("job-*")):
        if not (place / "start.json").exists():
            print(place.name, "missing start")
            continue
        request = read(place / "start.json")
        if request["plan"] != digest(plan):
            raise ValueError("Mismatched plan")
        label = f"{place.name} +{request['start_s']:.3f}s {request['stage']}"
        if not (place / "end.json").exists():
            print(label, "open or interrupted (no receipt)")
            continue
        receipt = read(place / "end.json")
        wall += receipt["wall_s"]
        cpu = receipt["cpu_s"]
        cpu_text = "-" if cpu is None else f"{cpu:.3f}s"
        print(f"{label} {receipt['status']} {receipt['wall_s']:.3f}s wall, {cpu_text} child CPU")
        if request["probe"] and receipt["status"] in ("ok", "drop") and first is None:
            decision = read(place / "decision.json")
            if plan["rule"]["cohort"] != "first":
                first = f"{decision['verdict']} at +{receipt['end_s']:.3f}s"
            else:
                print("  Timing control:", decision["verdict"])
    print(f"Measured wall {wall:.3f}s | first completed comparison: {first or 'none'}")
