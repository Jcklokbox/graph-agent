# One choice, two possible explanations

**The combined controller passed its frozen checks.** It preserved the
two specialists within the pre-registered margins, not perfectly. To try it
from the portable folder, run `python3 -B -S -m journey.demo` and look at
the `linked` block. For an audit run `python3 -B -S -m journey.mix sample joint`.
The [plan](LINK.md), [controller](linked.py), [worlds](town.py) and
[scoring](mix.py) were locked together at **e7e8ff1**.

The question is not whether two programs can each win a task when told
which task it is. On the same street, a choice now can take several
turns to pay, and **different choices can pay in the middle of that
delay**. The learner gets only readings and returns. Each tick it sends
one command. Both accounts learn from that same actual command, never
from a payment imagined for the rejected recommendation.

## What changed on the street?

Change one service while leaving the other alone. Compare the use of
the previously bad option to the same option in the unchanged twin,
after the hidden change time. Positive numbers mean more use, in
percentage points. Brackets show plus or minus two standard errors on
paired bundles, not a guarantee of coverage.

| Improvement | Counter response | Road response |
|---|---:|---:|
| Counter only | **+44.9** [41.0, 48.9] | +1.0 [-1.6, 3.5] |
| Road only | +0.3 [-0.7, 1.2] | **+56.8** [51.9, 61.8] |
| Both | **+46.5** [42.2, 50.8] | **+53.0** [47.7, 58.2] |

With only the road changed, the earlier parent gives just +0.3 on the
road. The route specialist already gives +55.9 there. The achievement
is preserving selective adaptation **without selecting a specialist by
task name**. The numbers are not success probabilities or proof of a
general causal model.

## What did it cost?

Three fresh populations, 32 independently seeded bundles each. An
unchanged street shared across its three interventions is one life,
not three independent observations. Each of eight controllers paid
for 528,384 actions across 1,536 lives. Main result: average the three
groups equally, as registered; this is not a raw sum across unequal
horizons. Do not compare these absolute scores to the other studies.

| Policy | Reward/100 | Immediate | Travel | Street |
|---|---:|---:|---:|---:|
| Linked | **59.374** | 68.213 | 56.000 | **53.908** |
| Sensor projections (views) | 58.219 | 68.417 | 54.288 | 51.953 |
| Earlier parent 5654bc7 | 58.089 | 68.366 | 53.942 | 51.958 |
| Immediate notebook (first) | 56.715 | 63.383 | 54.473 | 52.289 |
| Route specialist | 56.126 | 58.847 | 56.030 | 53.502 |
| Adaptive lag notebook | 55.385 | 59.797 | 53.857 | 52.502 |
| Discounted excess notebook | 53.988 | 55.636 | 54.114 | 52.215 |
| Diagnostic: linked without cue and site models (thin) | 59.307 | 68.284 | 56.045 | 53.591 |

- Versus the strongest fixed rival, views: **+1.154** [0.997, 1.312];
  west +0.611, south +1.289, north +1.563. Stable lives +0.993;
  stable tails +1.450; changed tails +2.074. Versus the parent:
  **+1.285** [1.137, 1.433]. All 12 frozen checks passed.
- **A real cost on direct payments**: -0.153 [-0.221, -0.086] versus
  the parent, including a loss in each population. Travel gives -0.030
  versus the route specialist. Both pass the pre-set non-inferiority
  test (three-error lower end above -1 per 100). On the street alone
  the route specialist trails by 0.405 [-0.084, 0.895]; a street-only
  advantage over this specialist is not established.
- **Do we need all of it? Not shown.** Removing the parent's extra
  cue and site mechanisms while keeping sensor pooling and route credit
  leaves a close competitor. The full advantage is +0.067 [-0.037,
  0.170], slightly negative in the north, with effectively identical
  expected returns on the paths actually used (59.404 vs 59.405).
  On this run the two used about 253 vs 185 summed worker seconds,
  including simulation and recording; these are not isolated inference
  timings. The thin version was a diagnostic, not a replacement chosen
  after seeing the scores. A direct test with informative delayed cues
  would be needed before dropping the extra mechanisms.

This compares fresh draws from specified synthetic worlds, not new
tasks invented by an outside evaluator. The route window, matching
of readings and evidence for delayed credit are finite approximations.
No claim that the default application, historical results or a general
intelligence benchmark improved. See `joint/summary.json` for every
paired contrast, `joint.log` for generation, `joint-verify.log` for
replaying the payments and the first bundle of each population.
