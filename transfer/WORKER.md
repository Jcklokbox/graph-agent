# A small entrance to the research code

**Not a product change or a generally preferred learner.**
[Worker](worker.py) is an experimental two-action controller for
anonymous binary observations. It is LongList from P106–107 with a
public one-call form and a readable decision. No fitted parameters
or external data to download. No law, task, port labels other than
the payment coordinate, marker location or clock input. This is
not how to run an official experiment: follow [State](../STATE.md)
for the live mandate, registry and launch procedure.

## One tick

The following example uses the standard library at import, NumPy
during updates. The tested environment was CPython 3.11.18 with
NumPy 2.4.6, single BLAS thread. From the project root:

```python
from transfer.worker import Worker

worker = Worker(n_inputs=4, n_actions=2, value_index=1, seed=7)
action = worker([1, 0.5, 0, 1])
print(action, worker.decision())
action = worker([0, 0.8, 1, 1])
```

The first payment is a placeholder. At step two the 0.8 belongs to
the previous transition; some of its causes may be much older. One
to sixteen nonpayment sensors. The alternative two-phase form uses
`step(x)`, `learn(y)`, `step(y)` and so on. A final `learn` can deliver
a last payment without another command. Read a decision **before**
paying for it. Build a new object only at birth.

A positive total gives action 1 probability 7/8; negative gives 1/8;
zero gives 1/2. `current` and `access` are internal bid components,
not guaranteed reward differences. `terms` describe the active offer
definitions, including inactive conditions and the joint price if
different. `delay=0` means the next received bill. An optional
`batched=True` accelerates physical fits on NumPy 2 while using
more transient memory; it is not another policy. If bit counts
are unavailable it falls back to the reference estimator.

## What to read

1. [Postal](postal.py), `step` and `learn`: actual cash, forecasts,
   randomization, memory and model updates in order. `Projection`
   values the next opportunity using the remembered signs already
   available by then. Later unknown inputs are given a crude prior.
2. [Dynamics](dynamics.py): supported partial physical tables and
   compatible completions; no supplied transition graph. The
   [batched alternative](roller.py) only replaces table fitting.
3. [Station](station.py): an observation, a remembered sign and a
   sensor condition propose a delayed contribution. Candidate
   generation uses the difference between the actual command and
   its conditional mean. Every example costs a real command.
4. [Quotes](quotes.py) and [Joint](joint.py): connect contributions
   to their paid dates. Coefficients are fit on chosen exposures.
   This assumes no unmodeled causes correlated with those choices.
5. [Coherent](coherent.py): compare recent selected questions on
   the same paid window. At coactivation either sign can change,
   not the magnitude. An interaction with a third term, a change
   in magnitude or a longer delay is not generally covered.

## Public replay

```sh
PYTHONPATH=development OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m transfer.exhibit
```

This imports the separate evaluator. Two open 5,248-step histories
are reconstructed, including edited copies. It checks the per-life
digest vector against P107, the two regenerated entries and the
common decision before a disagreement. Same decision, opposite
target. Use `--area long --index 3 --prior opposed` for another pair.
The more expensive `--audit` also checks all 96 LongList histories,
24 secondary replays with batching, two P100 Pocket lives, two P91
Retarget lives and one P37 life. These are reproducibility checks,
not fresh evidence. For the original study code always use the
revision in its own cost receipt. Production controller unchanged.

## One worked stream

[Adaptive](adaptive.py) has the same interface and timing. It adds
[replacement readings](reassign.py) and a [check of recent jointly
priced offers](contradiction.py). It is Amendment, not an ensemble.
Use it when inspecting the re-use and subsequent rejection of a
previously unpaid sign in P115. This is not a claim that the same
controller can price a new conditional switch on each tick.

```sh
export PYTHONPATH=development OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m transfer.capsule --write ../example
cd ../example
unset PYTHONPATH
python -B -m transfer.playback
python -B -m unittest discover -s transfer
```

Choose a **new directory outside version control** in place of
`../example`. The builder reconstructs one complete open history, checks
it against the published receipt set, then writes only the controller,
small tests, a playback driver and one stream of observations. There
are no command labels in the stream. Playback checks the command hash,
not a simulated world: if a policy changes, old future inputs may stop
making sense. Use the full checkout for decisions about new research.
For a broader audit use `python -B -m transfer.capsule --audit` in
the full checkout with the environment variables above.

## One physical rule can change before its price does

[Frontier](frontier.py) is the P128 NearMap policy with the same
checked one-tick interface as Worker. It has no evaluator imports.
Use it to inspect a **hypothesis** about a future reading that can
depend on the present command. It is not the packaged P115 example
above, a deployment, or a new default. A local affine forecast can
be correct long before a slow price estimator agrees to use it.

```python
from transfer.frontier import Frontier

learner = Frontier(n_inputs=14, n_actions=2, value_index=4, seed=7)
action = learner([0] * 4 + [0.5] + [0] * 9)
print(learner.decision())
```

For a conditional price, `switch` is the learned physical port;
`cases` are the arguments and signed coefficients for its 0/1
readings. `next` gives the old and actual forecasts (`long`, `used`)
in command order **0 then 1**. An unknown reading is null, and null
for the whole field means this comparison was never reached. Not all
decisions have a conditional term. Reading a forecast is not proof
of reliance: for a counterfactual see [P123](lens.py).

Public replay in the full checkout with the environment above:

```sh
python -B -m transfer.highlight --example
```

No extra data needed. This runs two matching fresh-at-birth policies
on **old** open schedules, NOT a persistent task. At the first
renewed offer inspect the paid choice and one fixed dispute before
its bill. The separate evaluator field knows which choice would be
better. The policy never receives it. Omit `--example` for the 50
registered replays, including two with the optional batched builder.
Compare against [the record](results/highlight.json) once published.

To rebuild the two **input** records outside the checkout for the
small worked example:

```sh
python -B -m transfer.highlight --example --write ../new-frames
python -B -m transfer.coupled --folder ../new-frames
```

The destination must be new. Playback knows the command digest but
no sequence of recommended commands. An edited record is inspected
on a copy and is never used as a new source of bills.
