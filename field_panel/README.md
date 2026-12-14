# Field panel 1.0 • maintain a record, not a league table

Historical **evaluation-only** branch cut at `1f2ba39`. Nothing here
is imported into the installed package or its training decisions.
See [the measurement history](HISTORY.md) and [the predeclared protocol](PROTOCOL.md). Its seven thresholds
were committed in `fb28270` and the executable protocol in `e3f1f80`,
both before the first score. [lock.json](lock.json) pins both commits,
hashes the runner, worlds, scoring, controls and protocol, and records
the main-tree provenance. These hashes detect accidental drift, not
tamper-proof signatures. All released cases are exposed regression
tests. Never optimize an agent on them and then call the same numbers
a fresh test.

For a timed development screen **before** paying for a full run, see
[the local lab](LAB.md). It can reject a proposal but cannot qualify one.

Raw action records and the frozen sibling stay outside this checkout. See
[archive inventory](../docs/RECOVERY.md) before the historical replay.

## Quick read (no agent execution, no dependencies)

From the repository root, not `development/`, use **CPython 3.11**
(first release: 3.11.18). No network access or model files are needed.

```sh
python -m field_panel.report
python -m field_panel.report --sources
python -m unittest discover -s field_panel -p 'test_*.py'
```

The first command regenerates all score cells from the actions, fresh
environment coins and programmed dynamics, verifies exact reward and
prefix traces, checks completeness, and compares the results with the
saved tables. **Not a retraining**. The second additionally checks the
source hashes and AST counters, including the actual v60 sibling in
the recovery archive. It cannot infer the truth of internal branch
counters from actions; an independent fresh run can. Use Python 3.11
for byte comparisons: floating-point summation differs on later Python.

- `data/first/records.json.gz` stores all 1,440 complete lives, action
  and reward strings, internal branch counters, partitioned by actor
  and bundle, plus per-file hashes and static counters in `id.sources`.
- `data/first/summary.json` holds the reward intervals, per-skill
  criteria and failures, matched distraction penalties, realized
  and model-implied reward, branch counts, and all paired contrasts.
- `data/first/skills.csv` is the flat 56-row table. Checks: A acquisition,
  B whole challenge, N negative control, D contrast ≥ .15, S Holm
  adjusted directional sign test. B is **not** zero-shot transfer.
  Only `first` is measured before new feedback, with 12 observations.
- `field_panel/card.py` draws a one-page Russian scorecard. Optional:
  ReportLab 4.3.1 and DejaVu Sans regular/bold. No rendering dependency
  for running, checking or comparing. Run the report check first.

```sh
python -m field_panel.card --out card.pdf
python -m field_panel.details --out protocol-ru.md  # first release only
```

The reader expects a verified summary. Use `--data` and `--edition`
to label the actual cohort and date of later measurements.

## Fresh run

Use an isolated Python environment with the pinned packages from
`development/requirements.txt`. The original CPU run used NumPy
2.4.6, Numba 0.68.1 and llvmlite 0.50.0. The optional card renderer
can live in a different environment. The v60 source belongs at
`../frozen-v60/development` (included) or pass `--freeze` to each
command needing those sources. The historical development export
contains exactly the 163 .py/.txt/.json files accepted by its tree
hash, excluding results and caches. A matching repository with the
historical commit can supply the files instead:

```sh
mkdir -p ../frozen-v60
git archive d2c4031bf14b236114e46009cd73fadb7a26f56c development | tar -xf - -C ../frozen-v60
```

The bundled branch starts later and needs no such export. Never use
the current alias at `development/agents/v60.py`. The runner refuses
any nonmatching v60 export or entry point. The main actor is the
default public Agent loaded from the exact package tree shared by
`e79d3f2` and this checkout, not a claim that their other files match.
The target revision of each controller is its **source closure**, not
the name of a branch on a moving remote.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m field_panel.run --out ../raw-check --workers 4 --shards 2
python -m field_panel.report --seal ../raw-check --data ../checked
cmp field_panel/data/first/summary.json ../checked/summary.json
cmp field_panel/data/first/skills.csv ../checked/skills.csv
```

The first measurement used two simultaneous invocations on disjoint
actors with workers 4 (v60, main) and 2 (all others), both two shards.
One worker and one shard are also valid: actors never share a process
with another variant. Each worker warms the import in a separate,
discarded one-step instance; every scored life constructs a new agent.
Save CPU time by resuming with exactly the same arguments after an
interruption. Never run two writers for the same actor/bundle. Each
completed bundle is a checkpoint. To check a long run, use
`python -m field_panel.progress --out ../raw-check`. This shows earned
rewards only for the largest contiguous initial set of bundles available
for **all** eight actors, without partial pass labels, significance or
early stopping. It does not check sources. Publication requires all 96 blocks,
all matched prefixes, all sources and an unused destination.

## Update deliberately, not on a timer

1. On a behavior change, keep the old release. Record commit, runtime,
   changed assumptions and intended comparison **before** inspection.
   Bring the panel into a clean worktree with the intended source
   trees. Never replace the historical control or pick the strongest
   research variant per task. If the interface is incompatible, report
   *not tested*, do not add privileged facts or simulate a missing skill.
2. On unchanged dependencies, reuse only unchanged actors' traces.
   The helper checks retained module hashes, Python version and the
   engine lock before staging. Identify **all** changed actors, including
   shared and newly conditional imports. An inventory cannot detect a
   runtime change in libraries or a module absent from the previous
   traces. With any doubt about that, rerun all. For example, with
   only the default Agent changed:

```sh
python -m field_panel.update --stage ../raw-next --change main
# Optional one-bundle integration check, one actor only. Keep the output.
python -m field_panel.run --actors main --out ../raw-next --cohort first --part 0
python -m field_panel.progress --out ../raw-next
# Resume, reuse the first bundle and finish all predeclared cases.
python -m field_panel.run --actors main --out ../raw-next --cohort first
python -m field_panel.report --seal ../raw-next --data field_panel/data/next
python -m field_panel.update --compare field_panel/data/next
```

   The one-bundle pilot is only for interface and execution errors, not
   for tuning or selecting a candidate. If the code needs a correction,
   start a *new* directory and disclose any exposure. Pilot mode uses
   the same frozen worker as the full run. Use the same environment
   variables, in particular the thread limits listed above.

3. Append to [the release record](HISTORY.md) with reward interval, paired
   differences against both tables and the previous version, changed
   A/B/N/D/S checks, first responses, code assumptions and known limits.
   Keep the evidence, including regressions. Use `--previous` to select
   a different old folder. Recheck the qualitative shortcut audit by
   reading new decision paths, not by inheriting the old conclusion.
4. To claim improvement, name a **fresh** cohort in advance, rerun all
   actors with `--cohort` and an empty output folder, and include the old
   version on the same fresh tapes for the comparison. Never pair two
   different cohorts. If the measurement, adapter, task definitions,
   control or pass criteria change, start a new protocol, rerun all and
   label the break. Do not mix or rewrite the old series.

Saved policy traces report the feedback actually earned. The recorded
expected reward is the evaluator's conditional payout for the choices
taken; it is **not** an actor forecast or the counterfactual reward of
another policy. The controls consume the same observations and budget,
not equal CPU. All confidence intervals are descriptive bundle-level
intervals. Seven tests with short binary lives cannot certify complete
intelligence or cover the full API.
