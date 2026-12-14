# Which experiments deserve more time?

Linux, GNU timeout and CPython 3.11. From the repository root, no install
for the example below. For the main agent use the [panel environment](README.md#fresh-run).
This adds an early paired decision and per-life recovery, not another
release procedure. Keep the existing `ar dispatch` and panel verification
rules where they apply. No agent changes, scheduled work or automatic promotion.

## From a loss to a decision

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m field_panel.lab losses renew discount
python -m field_panel.lab losses renew two

# Register before implementing. This example uses a known losing policy.
run=.run/check-renew
python -m field_panel.lab start "$run" --seconds 600 --candidate renew \
  --target silent --guard gap --pairs 3 --gain 1 --loss 1 --skill-loss 5
python -m field_panel.lab probe "$run" --seconds 30 || [ "$?" -eq 3 ]
python -m field_panel.lab status "$run"
```

- **losses** reads pinned, published actions. Full-life reward difference
  per 100 decisions = contributions before and after the challenge, both
  divided by 128. Post-hit is the preferred action rate difference **after**
  that challenge in percentage points. For example, Renew beats Two by 0.85
  on resource/null, but setup gives +2.28 and the rest costs 1.43.
  Post-hit drops 16.41 points. The first different action in an example
  bundle (zero-based bundle, one-based step) shares an input history.
  Later choices need not. No return for an unchosen action is inferred.
- **start** commits the question and one wall budget to a new directory.
  Choose the target and a distinct ability to protect. Name a panel actor
  or a trusted checkout-local `module:factory` taking a seed and returning
  a fresh `step(x)` / `learn(y)` actor. The file need not exist yet. Both
  built-in tables always run; use `--against` for a stronger simple
  alternative, the previous design or the mechanism removed. Repeat as
  needed. Do not mix v60 with extra actors in the same interpreter.
- **probe** pays for the first N bundles of fixed **development** tapes
  (`lab-development-v1`), not qualification data. Both tasks include their
  twins and noise also includes static. Every life gets a new actor and
  all 128 decisions; setup counts. Require the mean advantage over **each**
  reference to reach `--gain` on target/live and on the 50:50 live/null
  mixture. No other branch mean may lose more than `--loss`. Both use
  earned reward per 100. Optional `--skill-loss` also limits post-hit
  drops per branch in percentage points. It ignores independent hidden
  targets (null twins of noise, cue, gap and route). If a change pays
  but checking an unchanged world costs, decision.json also reports the
  empirical break-even change frequency for silent/swap.
- **DROP** (exit 3): stop spending on this proposal. **INVESTIGATE** (0):
  a wider test may be worth buying, not a pass. These are engineering
  choices on tiny samples, not significance tests. Don't tune and report
  the same tapes as fresh. Inspect the failure, try a different explanation
  or deliberately proceed to [a full comparison](README.md#update-deliberately-not-on-a-timer).
  Preserve the rejected evidence. No automatic next run.

## Use the clock without designing a new study

```sh
run=.run/audit
python -m field_panel.lab start "$run" --seconds 300
python -m field_panel.lab run "$run" --stage replay --seconds 30 -- python -m field_panel.report
python -m field_panel.lab run "$run" --stage demo --seconds 120 -- env PYTHONPATH=development python -m graph_agent --json
python -m field_panel.lab status "$run"
```

Any session accepts named jobs. Use trusted foreground commands only.
No shell is inserted. Standard input is closed, stdout/stderr go to
`job-*/log.txt`, and the argument list is saved: do not pass secrets.
Each job gets the **smaller** of its cap and the session remainder.
On timeout (exit 124) the supervisor kills the process group, preserving
flushed output and complete checkpoints. No graceful shutdown: don't
use it for destructive work. A separate GNU timeout guards against
supervisor loss. Detached processes are out of scope. Killing and
saving receipts can add scheduling overhead. Check `end.json` for a
timeout vs a command that itself exited 124, and for cancellation.

Status sums **serial, completed receipts** only, not worker durations.
Child CPU can exceed wall time. It is omitted on interruption. Gaps
are not attributed to thought or idleness. The first comparison clock
runs from registration through the first complete development verdict,
including coding time and failed attempts. It measures nothing before
registration. A generic command, timeout or timing replica cannot set it.
A job without a receipt is incomplete. Only one writer is allowed per
session; no fresh budget on retry or reuse after a reboot.

## Resume, profile, verify

Repeat the same probe command after interruption. Each whole life is
saved atomically, checked by replay, and reused without deserializing
a live agent. Do not rename or edit files. A checksum, the protocol lock,
local Python source fingerprint, Python version, numerical package
versions and selected environment settings catch accidental drift, not
tampering. Use a new directory on changes, including to data or external
dependencies the fingerprint cannot see. Cached and uncached controller
outputs are only comparable for deterministic, self-contained factories.

Use `probe ... --profile` on a new run to get `job-*/profile.txt` for
new candidate lives. In `decision.json`, step and learn are **inside**
play time; construction, imports and discarded warm-up are separate.
Check `cells/*.json` for per-life timings, including interrupted attempts.
Do not compare profiler timings to normal speed. For arbitrary Python
jobs pass `python -m cProfile -s time -m MODULE` after the double dash.

`--replicate` at registration uses the already exposed **first** panel
for timing calibration only. It accepts a frozen named candidate, reuses
both pinned table traces, checks every overlapping row exactly and exits
zero on exact reproduction even if the historical example would drop.
The [official verifier](README.md#quick-read-no-agent-execution-no-dependencies)
remains the source of truth. This screen never writes panel results.

## Cost check: one local Linux host, CPython 3.11.18

The measurement design was recorded before implementing the tools
(`1c65705`); the old performance results were already known. At
`8198762` we timed four paired runs in both orders, each with a fresh
worker, one thread and the same three published bundles (0, 1, 2).

| Renewal controller on exposed tapes | Full worker | Focused replica |
| --- | ---: | ---: |
| Candidate lives | 45 | 12 |
| Decisions | 5,760 | 1,536 |
| Median watched wall time | 5.833 s | 1.847 s |
| Median including the outer CLI | 6.004 s | 2.015 s |

Full: `field_panel.run --actors renew --cohort first --part 0 1 2` with
a fresh output directory. Focused: the question above with
`--replicate`, gain 1, loss 1, no post-hit gate. Both paths include
startup. All 12 shared lives matched the full worker exactly on each
run, including actions, feedback and counters. **68% less time to this
narrow answer** comes from omitting unrelated worlds. It is not a
per-decision speedup. It says nothing about total research time.

A 0.979 s cap stopped at 0.981 s after 5 lives. Only 7 were evaluated
on retry, with the same final traces and differences. On the separate
development example with a 5 pp post-hit limit, both references beat
Renew on the target pair (5.21 and 2.08 reward/100 respectively).
The rejection took 1.737 s of watched time; the same 36 lives with
candidate profiling took 3.694 s and gave identical records. In the
unprofiled example, 0.870 s went to learning vs 0.455 s to decisions.
The profiler identified posterior updates and repeated sums; no actor
optimization or fresh qualification is claimed. Profile selectively.
