# Dormant prices and changing the wiring

## P4 · separate a missed check from ignoring a changed bill

Before spending, [unpack the P3 loss](aftermath.py):
`PYTHONPATH=development python -B -S -m transfer.aftermath /path/folio`.
For every changed-world opportunity after the cut, count target bought,
missed before the first *different payment on paired histories*, or
missed after it. Keep even lives without such evidence. This difference
is an evaluator's observation, not an oracle inside the controller.

On "joint", Sketch: 22.08 / 25.67 / 52.26%; Combined: 68.97 / 26.00 /
5.03%. Every one of those 24 lives per policy reached a distinguishing
bill. The 47 pp gap is not a gap in finding the first such bill here.
This does **not** locate the mechanism after the bill. Other laws
also had pre-difference losses.

Test a 2 × 3 open contrast [in the table](reprice.py). Same folio
receipts and exactly the same active/passive partition criterion.
No link map. Check the original Sketch reproduces its tape.

- Timing: largest deviation in a trip vs selecting between immediate
  and largest later receipt by active fit minus best passive fit.
- When a dormant action is actually tried: keep all old mass, retain
  its existing 0.95 survival weight per missed visit, or reuse only
  the earlier RenewingRow estimator and age bonus. Only real outcomes
  update estimates. This last control also changes shrinkage and
  grading resolution, so it is not a pure dormancy ablation.
- Qualitative vetoes: price revision needs ≥15 pp better post-change
  use in "joint" while losing <5 pp steady hold there. Check losses
  before/after the distinguishing bill, not just uptake. A timing fix
  needs ≥10 pp better mean retention on lure across free/here/joint at
  the matched update and <5 pp loss on early/destination. Keep a
  simpler variant within 5 pp in both. Report remaining deficits vs
  Combined; no unqualified "solution" from compensating averages.
- All six old calendars, every task and signal law; no extra sparse
  probes. `transfer.study factor make` (cap 720 s), `sample` (300 s).
  No T4. Evidence for the ablation, not new independent confirmation.

### P4 decision · 17:20:59 UTC (conditional), repeat confirmed 17:21:08

[Factor summary](results/factor.json) · [cost and revision](results/factor-cost.json)
· `bc5c83e82f7abdb2b83c2c8f144c7250f7003ccb`. The control repeated
96 cases / 212,600 actions and bills from P3. Repriced all 1,275,600
ticks; regenerated 196,080 with exact actions on 96 selected cases.
No further tuning on these six calendars.

| Timing / estimate | Joint hold | Joint target use | Joint post-evidence misses | Lure hold* | Early + destination hold* | ms/tick |
|---|---:|---:|---:|---:|---:|---:|
| Peak / all | 86.52 | 22.08 | 52.26 | 68.88 | 92.92 | 0.090 |
| Peak / discount | 86.07 | 59.61 | 16.58 | 68.20 | 91.83 | 0.107 |
| Peak / renewable | 85.62 | 59.20 | 12.59 | 68.20 | 91.48 | 0.227 |
| Two / all | 90.86 | 18.63 | 47.92 | 91.41 | 92.31 | 0.169 |
| Two / discount (Reprice) | 90.64 | 56.88 | 12.66 | 91.03 | 91.35 | 0.205 |
| Two / renewable (Rebuild) | 90.59 | 64.06 | 4.81 | 91.59 | 90.68 | 0.463 |

All behavioral columns are percentages. *Average free, here and joint
equally. Not all prices cast new light on a possible change. The
post-evidence losses use all chances as denominator. **One** joint
Reprice life never reached a differing payment. Comparing sketch and
discount alone, the use gain was +37.54 pp [20.97,54.11] without any
new payment-alignment logic. Comparing Sketch with Align, early task
retention hardly changed, while lure retention rose by 22.53 pp with
no improvement to uptake. Two separate interventions, not a proof of
the internal cause of each mistake.

Keep both two-slot challengers. Reprice is cheap, but Rebuild had
7.18 pp more joint uptake [−4.39,18.74] and 11.41 pp more on "here"
[6.78,16.05]. Across all moving laws, Reprice/Rebuild/Combined earned
51.25/51.29/50.71, bought the improved option on 55.45/60.76/68.63%
and completed 37/33/41 of 72 chains. The cheaper method did not erase
the tradeoff. These comparisons do not settle whether a graph buys
transfer beyond this task design.

Next: change the encoding itself on new open calendars while preserving
paired observations, improve the return key without prescribing which
distinctions should affect the choice, and keep the previous controller
as a benchmark. Role changes **within** a life are a separate question.

### Evidence bundle 01

Optional owner-held folder archive `graph-agent-transfer-evidence-01.zip`,
SHA-256 `426a9d387858ff369367b2d7176c132531a6a1754d73606265ff181d8c89397f`.
Contains the four spent studies and checksums, **not** an execution clock.
Verify after unpacking with `sha256sum -c SHA256SUMS`; exact source
revisions and commands are in its README. Regeneration remains possible
from the repository alone.

## P5 · change the wiring, not the underlying choice

Open, new namespace `reflect:open:codes-1` (3 areas × indices 0–3,
early and lure payments; 12 matched calendars). Preserve prior
controllers and all earlier exposed records. Compare [codes](recoding.py)
for the same latent histories. Conditional on the same commands, the
net payments and feedback opportunities are unchanged.

- Axis: the old randomized layout. Woven: a further invertible binary
  linear transformation whose image of the extra coordinate flips at
  least two wires. Still, free, here and joint on **both**. Twist: a
  random bijection without one common displacement (free/joint only);
  expected failure. No controller receives the code type, true mask,
  calendar, relevant price, phase, role or event labels.
- Reprice, Rebuild and Combined unchanged in policy. [Fiber](quotient.py)
  changes only the return key in Reprice. Fresh does so for Rebuild
  (the name means renewed estimator, **not** fresh data). Pivot removes
  Fiber's local orientation convention. Only Fiber receives the extra
  *evaluation*, three paired pre-bill probes; these copies do not teach
  the paid learner.
- At step 64, vote for a single translation carrying the largest number
  of distinct words into the observed support. Reject ties, require
  ≤0.1 expected comparable directions in an idealized fixed-size subset
  of the observed affine span; a heuristic, not a significance claim.
  This detector followed inspection of the old P1 support and its
  missing pairs. Never retune it on this namespace. Within a pair use
  the first observed member as the local reference. Preserve the other
  bit for price contrasts. Modest extra startup work, quadratic in at
  most 64 distinct words. [Derivation and counterexample](first.md).
- Prediction: Fiber/Fresh will preserve the **entire** paid command
  and bill histories from axis to woven, not just mean income. The
  support score is unchanged; first-encounter orientation removes the
  coordinate dependence of split registration. A failure is a veto
  on exact invariance. But even a table that *never* compresses could
  pass this check. Separately require ≥15 pp higher woven hold vs the
  respective raw-key benchmark in both free and joint, within 5 pp of
  axis Reprice on each moving law (no protection claim if substantially
  worse). Compare still and "here", paired correctness, mean income,
  complete chains, post-change use, assignment coverage, differences
  ±2 stratified SE, and cost. Expose ambiguous and missed masks rather
  than reporting only the successfully decoded cases.
- If support is the limiting factor, separate missing observations from
  genuine ambiguity before increasing storage. Reject a claim of general
  recoding ability on twist failure. No T4 or default-policy promotion.
  `transfer.study codes make`: 1,440 cells, 1,500 s cap; `sample` cap
  480 s for all 6 policies × 10 laws on three task/area representatives.

### P5 decision · affine agreement passed, protection failed

[Scores](results/codes.json) · [cost](results/codes-cost.json) · original
source `452532077e35fca6b55fbd4e8e216e9767569ec4`. 3,182,400 paid
ticks. [Compare paired histories](parity.py) with
`PYTHONPATH=development python -B -S -m transfer.parity PATH/codes`.

- All 96 matched cells (**212,160** paid steps per rendering per method)
  had identical command and payment tapes under the new wiring for each
  of Fiber and Fresh. Fiber also matched every paired probe. Pivot,
  using the same discovered directions without local normalization,
  matched only 49/96, although average hold barely moved. The ordinary
  raw-key controls Reprice and Rebuild each matched 28/96. Combined
  matched none. These are paired trajectories, not 96 independent
  test units.
- Why exact agreement is plausible: affine relabeling preserves equality,
  the frequency of every pair difference up to renaming and the rank.
  If a unique direction is chosen, its orbits correspond. On that orbit
  the two possible local orientations differ by a constant flip; the
  first example removes it. Insertion order, observations, prices, ties
  and subsequent actions can match inductively. This would also work
  with the **wrong** direction, and a table using equality alone can
  be invariant while failing to learn. Hence the separate hold tests.
- On woven free/joint, Fiber retained 80.53/83.90%, vs Reprice
  50.07/53.39%, differences +30.46 [24.04,36.88] / +30.51
  [25.56,35.47] pp. Fresh vs Rebuild: 83.02/83.69 vs 52.32/50.37.
  **But** axis Reprice had 88.48/89.40. Fiber's 7.95/5.50 pp losses
  miss the five-point guard. On axis here/still, Fiber 89.86/92.64
  vs 92.35/92.64. Nonlinear free/joint: Fiber only 52.47/55.59%.
  No generic recoding or non-regression claim.
- Woven joint: Fiber earned 51.06 vs 49.45 per 100 ticks, yet bought
  the improved command on 37.25% of eligible occasions. Fresh 51.12
  and 60.94%. Costs ~0.19 and 0.38 ms/tick vs 2.30 Combined. Probe
  and source preparation times are outside those estimates.
- [Support diagnosis](support.py): `python -B -S -m transfer.support
  PATH/codes fiber` with that same import path. Among 72 moving axis
  cases Fiber identified 50/72 correctly at 64; the 22 others abstained.
  On those **same paid histories**, checking later would find 71/72
  at 128 and 72/72 at 256. All theoretical supports had only one
  nonzero symmetry. Mean hold was 94.03% on identified cases vs 63.69%
  otherwise. This is post-selection, not an intervention; later
  identification does not imply the same future actions.

## P5b · one bounded correction on the now exposed codes

If no mask is accepted at 64, allow a second check at 128 and a final
one at 256; otherwise stop. Never reopen an accepted mapping. Re-index
only actual purchases, at most once. Same numerical fee and ambiguity
rule. No calibration claim for these extra looks. Compare Patient
(Fiber) and PatientFresh (Fresh), and rerun Fiber to catch regression.
Same cases as P5, not new evidence. No new pursuit of a threshold:
require exact affine agreement and check old guard vs original axis
Reprice. Watch for incorrect merges, including still and adverse twist,
and worsening of post-change behavior. Report timing and extra lookback.
If it works, go to independently generated examples and changes of role
within one life; otherwise isolate the obstruction without claiming a
solution. `transfer.study patience make`, 720 s cap; `sample`, 300 s cap.

### P5b decision · 17:39:28 UTC · 90 paid repeats verified 17:40:06

[Patience](results/patience.json) · [cost](results/patience-cost.json) ·
`426ced6a982049d0327dad01118876492872ddec`. This was a targeted
repair **on exposed examples**. The unchanged Fiber control duplicated
all 240 cells / 530,400 paid ticks by actions and bills. Each new table
matched all 96 paid twins under the wiring change; Patient also matched
all 72 probed cells. Both found the correct mask in 72/72 moving axis
cases. Patient first accepted at steps 64, 128 and 256 in 50, 21 and 1
cases respectively. Neither merged in any of the 24 stationary-axis
cases. The nonlinear control still broke both tables (52–56% retention);
one selection in 24 per nonlinear role was not a genuine global mask.
The extra lookback and potential replay reach 256, not 64.

| Law | Hold Patient / PatientFresh | Improved target use | Chains of 24 | Income |
|---|---:|---:|---:|---:|
| still | 92.64 / 93.08 | 56.43 / 64.02 | 13 / 14 | 51.66 / 51.73 |
| free | 92.80 / 93.11 | 55.68 / 55.99 | 16 / 8 | 51.62 / 51.63 |
| here | 92.08 / 92.32 | 56.62 / 59.43 | 11 / 13 | 51.57 / 51.61 |
| joint | 93.44 / 92.96 | 42.20 / 68.65 | 7 / 17 | 51.52 / 51.64 |

Axis and woven are the **same histories** here; do not double the sample.
Patient's original-layout guard now held. In woven joint, retry vs
Fiber: +9.53 pp hold [7.67,11.40]. PatientFresh vs Patient: +26.45 pp
joint uptake [16.13,36.77] at ~0.464 vs 0.225 ms/tick. But the free
chains reversed. Keep both; no tuning here. The next question is whether
the *same* agent can learn to reassign relevance in a single life.
