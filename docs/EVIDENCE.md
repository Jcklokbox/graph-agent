# Evidence, known limits and history

Three different questions need three different checks.

| Question | Appropriate check | What it cannot establish |
| --- | --- | --- |
| Did the controller implement the stated decision? | [Closed-loop vectors](ALGORITHM.md#91-closed-loop-check-vector-no-external-input-data) and [mechanism tests](../development/tests/test_decisions.py) | Optimality, or agreement on unseen branches |
| Did this refactor preserve observable behavior? | [Run both checkouts](#compare-two-implementations) on identical inputs | A proof for every state, seed or machine |
| What did the earlier comparison against v12 find? | [Replay the saved verdicts](#replay-saved-verdicts) | Current quality or a new independent trial |

## Current behavior and limits

The refactor targets [the source immediately before it](https://github.com/Jcklokbox/graph-agent/tree/dc893b330976f92c97efd52fca7fa96bc458cfff).
That code **already differed from the accepted freeze**: the action split
in [§7](ALGORITHM.md#7-action-values) is a behavioral addition made after
qualification. Sharing forecast calculations was a separate optimization.

- **A known boundary effect:** with five zero sensor bits, two actions,
  seed 1 and two real observations per action, payoffs `(.49,.51)` select
  action 1. Shift both by `.02` and `(.51,.53)` leave an exact tie. The
  evidence test sees bin membership; the value estimate also uses real
  amounts. This witness concerns a constant context, not all rewards.
- **Two different reasons to explore:** on the [default example](../README.md)
  the first-action pull changes the winner. On the blinking-cue test at
  step 69, action 0 loses on optimism alone but wins when its fixed forecast
  receives the information option. Tests check the actual scores, not just
  the explanation string.

`graph_agent.Agent` is the runtime. In the development harness, `current`
and `v60` select it; the default in `eval.benchmark`, `eval.screen` and
`eval.scripts.ar5_controller_run` now points here. Specify other agents
explicitly. [Comparators](../development/baselines/) and [legacy experiments](../development/legacy/)
remain available to the loader, not installed or imported by the runtime.
The historical internal `models.*` and numbered file paths are not a public
API; use the pinned revision for old scripts or pickled objects. Passive
prediction experiments remain separate from control.

## Compare two implementations

In an environment with the [numerical dependencies](../development/requirements.txt),
run from the repository root with a local, trusted checkout of the earlier
source. For example, with the original commit available in Git:

```sh
export OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
old=$(mktemp -d)
git archive dc893b330976f92c97efd52fca7fa96bc458cfff development | tar -x -C "$old"
python tools/compare_controller.py "$old"
```

The [comparison](../tools/compare_controller.py) runs each tree in its own
process, reading the actual scores during action selection. It compares
binary64 scores, actions, cached sensory predictions and both decision and
factor RNG states at every step. Checkpoints also hash selected learning
tables, replay rows, regime and process statistics. These are **selected
semantic fields**, not a comparison of Python object layouts.

The 1,250 steps include both §9.1 examples, three constant-payoff pairs,
non-default draws with the value channel in the middle, an information
reversal and exposed prefixes for cancellation, serial reversal and delay.
There are 44 state checkpoints. The input set is deterministic and neither
samples a new cohort nor updates stored results.

On a numerically compatible machine, also request the exact score hashes
from §9.1 and bit-level checks of the standalone fixed-route diagnostic:

```sh
(cd development && GRAPH_AGENT_BINARY_CHECK=1 python -m unittest discover -s tests -p test_decisions.py)
```

The normal suite always checks exact actions. Binary comparisons depend on
the [numerical stack](ALGORITHM.md#9-numerical-conformance); inspect the
first divergence rather than loosening a tolerance around a tie.

## Replay saved verdicts

The **frozen** v60 comparison used 20 seed blocks across 15 settings
(300 pairs, 600 episodes). Against v12, the mean normalized difference
was **+0.049716**, two-sided 99% interval **[+0.002288, +0.097145]**;
the registered lower-bound margin was −0.02. Six of 15 setting means were
negative. Two settings (`aut-fooddelay3-noise1` and `dist-delay3-noise2`)
account for 99.6% of the net normalized gain. This is not a uniform win.
See the [episode journal](../development/results/ar7/dev20-v60/episodes.jsonl)
and the [frozen report](https://github.com/Jcklokbox/graph-agent/blob/dc893b330976f92c97efd52fca7fa96bc458cfff/docs/research/AR7.md).
Blind T4 was not opened.

These are read-only audits, not fresh evaluations. From `development/` with
`requirements.txt` installed:

```sh
GRAPH_AGENT_MACHINE=1 python -m research.ar5_validate results/ar5/gate3
python -m research.ar7_gate audit results/ar7/dev20-v60
```

From the repository root, run `bash tools/check_evidence.sh` to perform the
same byte-for-byte comparison as CI. It captures audit output in a temporary
directory and leaves the saved evidence untouched.

The accepted reports are:

- [D65 / 3b-1 verdict](../development/results/ar5/gate3/validation.json)
- [v60 / 3b-2 verdict](../development/results/ar7/dev20-v60/DEV.json)
- [v60 freeze](../development/results/ar7/dev20-v60/freeze.json) and
  [audit hashes and checks](../development/results/ar7/final-audit.json)

The recorded content identities refer to the original code, not the current
checkout. Retired numbered agents are available from the corresponding
research revisions in Git history. To reconstruct a frozen code tree, export `development/` from its
registered commit into a scratch directory with `git archive`:

| Freeze | Commit | Content tree |
| --- | --- | --- |
| D65 | `ac37d503f3d0f655bbfca616f0766b9154d9a3b5` | `6f619568dc90` |
| v60 | `d2c4031bf14b236114e46009cd73fadb7a26f56c` | `6ba39c831f35` |

For retired experiments, reports, and documents, inspect the pre-cleanup Git
revision rather than restoring a bulk archive to the working tree:

```sh
git ls-tree -r --name-only a17d4d26 -- archive development/results docs
git show a17d4d26:<path>
```

Fetch repository history first if the checkout is shallow and the requested
commit is missing. Historical seeds and partially completed gates remain spent.
The AR-6 paired runner is retired; its block IDs remain in
[`spent_cohorts.py`](../development/research/spent_cohorts.py), and its original
runner and incomplete evidence remain at the pre-cleanup revision above. The
AR-7 command accepts only `audit`: it reconstructs the registered stage
program and recalculates the verdict without starting workers or writing files.
The `lock` and `run` commands and AR-7-specific calibration scripts were
retired. Restore the frozen v60 source revision above to inspect how the
original run was executed, not to reuse its cohort as independent evidence.

## Exposed question: what should one failed expectation change?

Local research only. The [prototype](../development/research/revision.py)
and [door comparison](../development/eval/scripts/door_probe.py) are not
part of the installed controller. No blind or historical gate is used.
[Follow-up: which experiences belong together?](DISCOVERY.md)

**Prediction fixed before scoring.** A learner that combines a long-term
estimate, a short-memory estimate and single-sensor estimates may respond
differently to an isolated failure, a lasting reversal and a cue-dependent
change. A table keyed by every sensor, a pooled estimator, a recent-only
estimator, win-stay/lose-shift, two family ablations and the unmodified
controller are competitors. All act freely and see only their chosen payoff.

There are 60 blocks (seeds 0 to 59), balancing both door labels, three
signal positions and both signal polarities. In each block, three worlds
share stimuli, lapses and learner seeds. The winning door usually pays
with probability .8, its rival .2. At trial 24 all three worlds deliver
the same contrary outcome for either possible action. In one it is a
one-off lapse; in another the good door changes permanently; in the third
it follows a signal, which changes at trial 24. The signal first returns
at trial 48. The last two worlds then have identical observed histories
and require opposite actions: paired first-return accuracy is **exactly
one half** for any policy using only that information and the same random
stream. This is an integrity check, not an achievement.

After 48 more trials with the signal balanced and interleaved, probe four
combinations of the signal and one nuisance bit from the same pre-outcome
snapshot. No probe receives feedback. The primary count is the number of
blocks with **all eight** actions correct across the reversal and cue
worlds, not a count of independent probe trials. Also report correct
stable behavior, spurious sensitivity to nuisance, and actual payoffs
during re-exposure. An explanation is insufficient if it needs a lucky
time correlation or changes its mind on irrelevant cues.

Keep an extra family as a hypothesis only if it improves that joint
count over its ablation. If a simpler comparator does as well with no
worse stable count or re-exposure return, prefer the simpler account.
Treat a trade-off as a trade-off. These are descriptive checks on a
single constructed scene, not model selection on fresh data.

**Observed on this design.** A pass in a single world requires four
correct choices, one per combination of signal and distractor. The joint
column requires all four in **both** reversal and signal worlds. Counts
are out of 60. Payoff is the mean actual binary outcome during trials
48–95, equally weighting all three worlds.

| Learner | Joint | Isolated lapse | Reversal | Signal | Payoff |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unmodified controller | 0 | 27 | 31 | 0 | .4980 |
| Stay on success, swap on failure | 0 | 49 | 49 | 0 | .6209 |
| Pool all history | 0 | 59 | 25 | 0 | .5668 |
| Last eight trials | 0 | 59 | 58 | 0 | .6922 |
| Full sensor table | 4 | 53 | 4 | 54 | .6992 |
| Mixture without single-sensor rules | 0 | 60 | 59 | 0 | .6949 |
| Mixture without short memory | 32 | 59 | 33 | 59 | .7297 |
| Full mixture | **55** | 59 | 55 | 60 | **.7840** |

Each rule estimates success separately per action from counts with a
half-count prior. Only the chosen outcome is observed. Before updating
counts, the rule earns weight according to the probability it assigned to
that outcome. Averaging the forecasts is useful here: over the same blocks,
the full mixture passed 24 joint cases that the no-recent variant missed,
and lost one the latter passed. But on reversal alone, omitting cue rules
earned **.807** rather than **.747**. Learning a signal when a change
merely coincides with it can cost real rewards.

**Why the current controller struggled (post-hoc replay).** Of 8,640 real
choices during trials 48–95, 8,348 were exact ties. In the signal world
all 240 final probes tied. Actions affect payoffs, not the visible bits.
The [direct action split](../development/graph_agent/reward.py) requires
an unchanged context; it was never eligible on those real choices or
probes. Without a control slot or a relevant residual cue the planner
compares identical destinations. Zero joint passes does **not** mean zero
successful actions.

This is a small contextual bandit with a preselected menu of explanations.
It does not show discovery of new concepts, causal identification, or
transfer to longer action sequences. The original controller has not been
replaced. A research direction worth carrying forward is to learn about
the payoff of an action **even when it changes no external sensor**.

From `development/` with the normal dependencies:

```sh
python -m eval.scripts.door_probe --example 0
python -m eval.scripts.door_replay
python -m eval.scripts.door_probe --workers 4 --save /tmp/door-replication
```

The example prints actual estimates and leading rule weights, not a cause
label. Add `--json` for all rules. Trial numbers start at zero. The [replay](../development/eval/scripts/door_replay.py)
recomputes the [summary](../development/results/doors/summary.json) from
the [journal](../development/results/doors/episodes.jsonl) and rechecks
the original controller against it. A fresh local run requires a new
output directory. The hypothesis, learner and schedule were fixed in local
commit `eec372a389764a31d8f7250e58b63f851f9f61b2` before scoring. All
these cases are now exposed, not a qualification cohort.

## Historical notes

The following are **previous research records**, not instructions or
alternative live specifications. They remain at `dc893b330976f92c97efd52fca7fa96bc458cfff`.
A complete checkout can read any one with
`git show dc893b330976f92c97efd52fca7fa96bc458cfff:docs/research/<file>.md`.

- [Earlier architecture](https://github.com/Jcklokbox/graph-agent/blob/dc893b330976f92c97efd52fca7fa96bc458cfff/docs/research/ARCHITECTURE.md), [design hypotheses](https://github.com/Jcklokbox/graph-agent/blob/dc893b330976f92c97efd52fca7fa96bc458cfff/docs/research/LAWS.md), [roadmap](https://github.com/Jcklokbox/graph-agent/blob/dc893b330976f92c97efd52fca7fa96bc458cfff/docs/research/ROADMAP.md)
- [AR-6 handoff](https://github.com/Jcklokbox/graph-agent/blob/dc893b330976f92c97efd52fca7fa96bc458cfff/docs/research/AR6.md), [AR-7 qualification](https://github.com/Jcklokbox/graph-agent/blob/dc893b330976f92c97efd52fca7fa96bc458cfff/docs/research/AR7.md), [experimental reward partitions](https://github.com/Jcklokbox/graph-agent/blob/dc893b330976f92c97efd52fca7fa96bc458cfff/docs/research/REWARD_PARTITIONS.md)
- [Original standalone spec](https://github.com/Jcklokbox/graph-agent/blob/dc893b330976f92c97efd52fca7fa96bc458cfff/docs/research/V60_SPEC.md), [mathematical commentary](https://github.com/Jcklokbox/graph-agent/blob/dc893b330976f92c97efd52fca7fa96bc458cfff/docs/research/V60_MATH.md), [observations and local probes](https://github.com/Jcklokbox/graph-agent/blob/dc893b330976f92c97efd52fca7fa96bc458cfff/docs/research/V60_PATTERNS.md)
