# Changing the role of the very same observation

## P6 · can a previously irrelevant distinction become useful and then irrelevant again?

Open screen on new generated lives, not a closed test. [Scorer](cycle.py)
and [clock ablations](fading.py). Same appearance throughout. The bit
changes the advantageous action only when the rule combines it with an
earlier cue. Compare both orders (free → joint → free, and its reverse).
The actor gets none of those labels. Randomized phase lengths, payment
positions and commands. No learner resets between phases.

- Three matched paid histories: A-A-A, A-B-B and A-B-A. Check the first
  two up to the first different bill on the initial switch and the latter
  two up to the first different bill on return. No forcing thereafter.
  Keep all lives. The branches count paid ticks, not independent samples.
- Score the changed and protected opportunities separately. For affected
  visits report the first and last 16 after each switch, acquisition
  before the first switch, and same-visit target uptake minus the branch
  in which the change was absent. Guard: worst protection of unaffected
  visits in the changed phases and the B continuation. Stay A: worse
  of stationary A in the last two phases; stay B: B continuation.
  Require at least 2/3 correct on **all six** acquisition, switched,
  returned, protected, stayed A, stayed B for each full-chain success.
- Reference Patient. Compare PatientFresh, previous Combined, and three
  changes to Patient using the old 0.95 clock: also age an actively
  sampled price, age the evidence choosing a split/payment position,
  or both. The latter is not forgetting which words were seen. Price
  estimates and the evidence to select them can disagree.
- Measure each direction. Seek at least +15 pp on the weaker of
  switch/return vs the reference; prefer the least cost variant
  within 5 pp. Reject a general improvement claim if any stay or
  protected metric drops by >5 pp, or either switch or return remains
  below 75%. Show the full chains and early losses even on a pass.
  A higher return score alone could be mere refusal to switch.
- Six calendars (three areas × indices 0,1), early/lure. Equal area and
  calendar weights, descriptive intervals only. Prior codes are spent.
  `transfer.study cycle make` (cap 1,200 s) and `sample` (480 s).
  No change to the default or use of any sealed cohort.

### P6 decision · provisional 17:50:19 UTC, 36 repeats verified 17:51:44

[Paired results](results/cycle.json) · [cost](results/cycle-cost.json) ·
`637a7fafcf02a0ad5760f108cfe7df0c05a69fd5`.
144 cells, 1,454,148 ticks. 12 task/calendars in six equally weighted
calendars per order. Affected decisions, %; F = bit irrelevant first,
J = important first. Last column: worst change to **any** of guard or
stay measures in that order relative to Patient, pp.

| Start | Policy | First 16 | Switch tail | Back 16 | Return tail | Full /12 | Protection Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| F | Patient | 6.77 | 70.83 | 28.65 | 85.42 | 6 | 0 |
| F | PatientFresh | 22.92 | 67.71 | 32.29 | 81.25 | 5 | −6.77 |
| F | Combined | 26.56 | 71.88 | 44.79 | 83.33 | 8 | −12.50 |
| F | Prices | 10.94 | 75.00 | 39.58 | 91.15 | 7 | −5.73 |
| F | Rules | 57.29 | 82.29 | 55.21 | 77.08 | 8 | −10.94 |
| F | Both | 57.29 | 89.58 | 51.56 | 81.77 | 8 | −13.54 |
| J | Patient | 7.29 | 58.33 | 36.46 | 86.46 | 6 | 0 |
| J | PatientFresh | 9.38 | 72.40 | 38.54 | 84.38 | 8 | −6.77 |
| J | Combined | 19.27 | 70.31 | 39.06 | 83.85 | 6 | −11.46 |
| J | Prices | 11.98 | 62.50 | 35.42 | 92.19 | 6 | −4.17 |
| J | Rules | 51.56 | 80.21 | 55.73 | 82.81 | 8 | −13.54 |
| J | Both | 46.88 | 79.69 | 63.54 | 84.38 | 7 | −10.94 |

**No general repair.** Both improved the weaker tail by +10.94 / +21.35,
but lost a guard in each order. The switch-only paired differences were
+18.75 [0.50,37.00] and +21.35 [9.80,32.91] pp. Both earned merely
−0.015 [−0.127,+0.097] / +0.065 [−0.075,+0.206] per 100 ticks more.
Its 0.725 ms/tick cost about 2.3× Patient. Combined cost 3.32 ms/tick
for less pay. These are small open screens, not population bounds.

Two exploratory checks on **these same receipts** make timing or a
delay to first evidence unlikely to explain the large early loss alone.

1. [Phase check](phase.py). All matched branches received a different
   bill in the relevant phase. Patient passed only 0.33 / 0.25 affected
   opportunities on average before that first discrepancy. Still,
   it got just 6.77 / 7.29% right across the *whole first 16*, compared
   with 4.17 / 5.73% on matching unchanged branches scored against the
   new target. This does not imply the first bill was conclusive.
2. [Readout](readout.py). Is a useful forecast already on the ledger?
   Replay the fork page using only its prior paid choices. Check that
   its maxima contain every actual fork choice after the key is fixed.
   All 24 Patient paths qualified. On the switch tail its slot was correct
   on 100%, yet it selected the true grouping only 64.06 / 44.27%.
   Using the evaluator to identify the right existing grouping rather
   than the usual winner gave 93.75 / 94.79% correct **on those same
   histories**. No invented receipts or feedback to the actor. This
   privileged offline diagnostic is not a new policy's performance.

The exposed controls justify testing whether one must pick a single
two-way grouping in the first place. Do not optimize the decay here.

## P7 · pool the trip, not the prices?

One factorial comparison on the **exposed** P6 cycles. Preserve the
shared visit key for aligning payments, but keep the residual in the
address of the price ledger. The affected half should then be able to
change without relearning the others. Counterprediction: pooling is
what made the estimates reliable; fragmenting them will waste visits.

- [Side and mutual](cells.py): pick the prior event by side or pick a
  common event from summed evidence, always price its four cases
  separately. No assumed truth table, phase clock or marker identity.
  Cross both choices with Patient's dormant-price estimate, an additional
  0.95 active-price clock, and the previous renewal estimate. Require
  exact overlap with Patient and PatientFresh. Use Both in P6 for the
  early adaptation comparison.
- A candidate for **new open testing**, not acceptance: vs Patient
  require ≥20 pp switched first-16 gain and ≥10 pp switch-tail gain,
  return tail ≥80%, no loss >5 pp on any guard or stay, no pay loss
  >0.10 per 100 ticks, all by order. Report both early losses, both
  complete chains and cost. Prefer the least machinery within 5 pp.
  Do not retune on these cases; a failure calls for testing the
  choice of grouping, not a larger sweep of the same clocks.
- Same six calendars, tasks, weights, prefixes and rule orders as P6.
  `transfer.study cells make` (600 s), `sample` (360 s).

### P7 decision · 17:55:45 UTC; 48 repeats verified 17:56:24

[Cells](results/cells.json) · [cost](results/cells-cost.json) ·
`72bce48cba8194eb7162b7e12a18781bba2c3b10`. All 48 older cells
(484,716 paid ticks) matched by actions, payments and scores. The new
screen costs 1,938,864 ticks. F / J by starting rule as above.

| Price address and update | First 16 | Switch tail | Back 16 | Return tail | Full /12 | Worst protection Δ |
|---|---:|---:|---:|---:|---:|---:|
| Side | 19 / 13 | 76 / 68 | 40 / 43 | 77 / 71 | 6 / 4 | −1 / −8 |
| Side, age | 31 / 22 | 74 / 71 | 32 / 31 | 89 / 81 | 8 / 5 | −5.21 / −8 |
| Side, fresh | 32 / 31 | 71 / 74 | 36 / 36 | 81 / 82 | 5 / 6 | −4 / −10 |
| Mutual | 18 / 12 | 84 / 73 | 29 / 34 | 83 / 78 | 9 / 8 | −2 / −4 |
| Mutual, age | 28 / 24 | 90 / 88 | 28 / 30 | 88 / 85 | 12 / 10 | −4 / −3 |
| Mutual, fresh | 23 / 33 | 90 / 91 | 28 / 31 | 90 / 91 | 11 / 11 | −4 / −4 |

**No pass.** Both mutual updates made 22/24 full chains vs 12/24
for Patient (orders share a calendar; not 24 independent replications).
Both were also cheaper, 0.107 and 0.167 vs 0.335 ms/tick. MutualFresh
earned +0.225 [0.046,0.404] / +0.323 [0.209,0.438] per 100 ticks, and
its switch tail rose +19.3 [−0.2,38.7] / +32.8 [8.8,56.8] pp.
Yet the early gains were +16.15 / +25.52 pp, missing the first
order's threshold. MutualRecent missed the other order (+21.35 / +16.67).
Neither approaches Both's first-16 performance in P6. The mean omits
neither this early damage nor the many neutral steps that dilute it.

Retain these as controls. Do not spend another reversal run on selecting
a clock. The limiting question now is whether any of these ledgers
preserves the skills that led to a graph in the first place.

### Evidence bundle 02

The complete P5, P5b, P6 and P7 synthetic receipts are in the owner's
Library as `graph-agent-transfer-evidence-02.zip`, 3,593,258 bytes,
SHA-256 `b918300c0ec5fa660391d17bed1b74a31c59678c62de88ad1d3b78d4d29d4856`.
Check all 2,505 lines of SHA256SUMS in the extracted folder. Read
README.txt for the per-study revision and how to repeat actions.
All can also be regenerated offline from the pinned source.

## X02 · optical aliases without the wiring

Free exploration, 18:00:58–18:02:08 UTC, during already registered P8.
An exposed structure diagnostic, **not** another training run. Before
measuring I expected that at least 3/4 of the paired fork appearances
would be identifiable within 256 frames but not the precursor pairs.
The original binary positions are useless after an arbitrary bijection.
Can a method that sees only the order of anonymous words do better?

[Neighborhood heuristic](aliases.py) · [control](neighborhood.py).
Use P5's 24 spent calendars/tasks, nonlinear code, first 64/128/256
sensors on action zero. Secondary probes cycle through allowed actions,
or permute the same words before looking for a match. No value channel.
For each two words sum the savings from coding incoming and outgoing
neighbor counts together rather than separately, using a symmetric
Dirichlet with total concentration one on the observed vocabulary.
Require a unique positive reciprocal best. Overlapping votes: this is
a compression score, **not** a probability or test of independence.

- Fork matches /24, no false pairing on ordered paths: 19,24,24
  under both action schedules. Shuffling gave 2,1,1 correct at action
  zero and 2,0,0 when cycling.
- Two precursor signs ×24: 8,12,8 correct with action zero; 14,15,11
  when cycling. At 256 with action zero **34/48** were incorrectly
  paired, six abstained. CPU for all probes ~0.745 s.
- A true limitation: the four precursor colors are exchangeable under
  these fixed actions if we see only sensor order, not feedback. The
  latent sign is drawn independently; conditional on its arrival the
  coin is fair, and neither sign nor coin selects the next frames.
  Relabeling the colors can change the true matching without changing
  the law of the visible sequence in this diagnostic. A successful
  pooling key for a **visit** is not a license to erase the separate
  precursor colors when learning **prices**.

This supports testing local return keys with finer prior events. It
does not identify the valuable decision in an unknown world, predict
a learner's action or settle whether the extra machinery pays.
