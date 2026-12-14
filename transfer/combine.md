# When two different memories govern the same choice

[Current record](README.md) · Open research only.

## P21 · one action may need two different memories

**Opened 19:48 UTC.** [P20](visits.md) and P19 raw paid tapes:
owner Library `graph-agent-transfer-evidence-08.zip`, 3167514 bytes,
SHA-256 `e2045e5ac21ec4608ce4192c1b3432c19f93d66c86a284e132f8fb49cb59cd54`.
P20 tested a command effect, P11–16 a remembered observation. Neither
showed that **one** learner could coordinate both on the same choice.
Simply dividing experience by a remembered cue can assign credit
to the wrong preceding command. Remembering everything together can
erase which command is worth using.

[New open Grove](grove.py). One target reading recurs for 256–320
visits. A previous cue with two random alternatives is followed by
1–4 paid neutral words; visits to two unrelated shops are mixed in.
One learner starts empty in each life; no names, mode, marks,
intervention command or reward schedule are supplied. Three schedules
of measurement: three commands with exact or binary bills, four
commands with three-coin bills. Eight calendars each. Same exogenous
readings and draws across four price maps; commands may diverge only
after a bill differs;
recheck the prefix of every pair through the first separating charge.

- H0 or H1: one is worth 95, the other 5. A separate C pays 25.
  An extra command, if present, pays 5. **Signal:** which harvest
  is valuable depends on the earlier cue. **Prepare:** even the
  correct harvest is worth only 45 unless the preceding command
  *on this visit stream* was C. Plain has neither requirement; Joint
  has both. Random hidden commands, interleaves and sensor codes.
  Use expected income and DP loss on the last 64 visits (optimal
  harvest identity plus the finite-horizon price of preparation).
  Compare whole-life realized income and the two other shops too.
- On the **first eligible** occasion in the final 32 visits in each
  state (ready, also depleted where necessary), fork before indexing
  the cue. Sham must match actual recorded commands. Change only
  that cue in the other branch. Neutral payments shared regardless
  of intervening choices. Stop the fork **before** a new target
  payment. Score the stationary rule: both harvest identities correct
  when ready and both C when depleted. This is not the only optimal
  finite-horizon tie-breaking rule. Missing a required state is a
  failure of the full test, not a disappearing denominator. No shadow
  action or bill enters the original agent; count the extra calls.
- [Weave](weave.py) compares past events on each word, charging
  the prequential search penalty of Race. Its marker can separate
  current prices, but **not** whose previous command matters. Next
  visit value = average of the best second choices *conditional
  on the next marker*, using observed marker frequencies. Reprice
  the chosen split from up to 128 actual transactions on a marker
  change. The first 128 real steps define at most 16 landmarks and
  are themselves charged and reindexed once. No clock expert, labels
  or selected policy by world. Failure is plausible if the cue will
  not pay until the meter has learned preparation, and conversely.
- Ablations: NoFuture (immediate conditional bills only), SeparateVisits
  (different markers start different chains). Include PlainAge, ArmAge,
  WeatherArm, MixedRace and Context. To advance, Weave must beat
  the strongest fixed other policy on Joint late income by ≥5, lose
  ≤4 to the strongest in each control, lose ≤5 at the other shops,
  and pass all required paired probes in ≥45% of Joint, ≥75% Signal,
  ≥70% Prepare, ≥85% Plain. Report 24 counts and nominal descriptive
  ±2SE, not independent confirmatory significance. Selection of the
  best comparison is itself data-dependent.
- If a missing effect can be localized, probe whether a **learned**
  marker was even selected before trying a repair. No direct oracle
  marker in the scored learner. If positive, require novel interacting
  or delayed demands and old-panel cost checks before generalization.
  `transfer.study grove checked`, cap 1,200 s and mandatory rotation.

### P21 decision · 19:55 UTC

**Advance Weave as an open immediate-bill prototype. Do not promote
it to the product.** [Results](results/grove.json), [cost](results/grove-cost.json),
source `8442bec2b02183957b0b43897af25801aa3c3dd3`. 768 lives, 1,226,912
paid commands, 10,060 extra probe steps; 1,152 common-prefix tests;
96 complete repeated lives (149,408 steps), 59.58 wall / 339.49 child
CPU seconds. Expected cents/visit on the final 64 target visits;
counts require both cue answers and, when required, both preparation
answers. All four questions matter; absence counts as failure.

| Learner | Plain | Signal | Prepare | Joint | Full probes / 24 in the same order | Other shops | All paid | ms/step |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| PlainAge | 92.99 | 44.52 | 44.26 | 28.13 | 22, 0, 3, 0 | **77.35** | 55.39 | .010 |
| ArmAge | 93.22 | 47.90 | 56.33 | 33.15 | 23, 0, 18, 0 | 76.21 | 55.86 | .032 |
| WeatherArm | 93.12 | 49.21 | 56.23 | 33.57 | 23, 0, 16, 0 | 75.92 | 55.85 | .060 |
| MixedRace | 88.61 | 89.02 | 44.10 | 41.25 | 20, 19, 1, 1 | 75.58 | 56.94 | .058 |
| Context | **94.14** | 88.98 | 53.68 | 42.17 | 24, 23, 12, 0 | 77.21 | 58.20 | 1.402 |
| NoFuture | 92.19 | 91.25 | 45.64 | 45.05 | 24, 23, 0, 0 | 77.14 | 58.07 | .066 |
| SeparateVisits | 93.17 | 91.91 | 56.33 | 48.97 | 23, 22, 18, 0 | 76.15 | 58.41 | .067 |
| Weave | 93.02 | **92.07** | **56.33** | **55.92** | **23, 22, 18, 14** | 76.15 | **58.69** | .067 |

Joint vs SeparateVisits **+6.95 [6.31,7.59]**, vs Context
+13.75 [12.83,14.67], vs NoFuture +10.88 [10.38,11.38].
All 24 calendars positive vs every fixed rival, smallest vs the
strongest +3.91 (coin 4). But all paid vs Context only **+0.48**
[0.33,0.63]. Other shops −1.06 [−1.66,−0.47] vs Context; point
floor met. There is no general dominance. At the probe Weave got
the needed harvest alternatives 23/24 but the two preparation
commands only 14/24. Full 7/8 on exact readings, 4/8 binary,
3/8 four-command. The latter is not a noise-only contrast.

[Role replay](roles_used.py) verified every Joint Weave action
(2.26 further CPU seconds). In all 1,536 late choices, its winning
marker was **one signal since the preceding visit**. Never one
signal against the other. One signal per cycle makes these equivalent.
636/643 ready and 634/893 depleted actions matched the stationary
rule. Do not infer a general ability to select the latest event.
And SeparateVisits removes both the cross-marker predecessor and
the averaging of future markers: isolate the two effects next.

[Size probe](retained.py) on four 0 Joint, traced at six instants,
1,416 paid commands per learner repeated, 2.95 additional CPU seconds.
Final reachable Python object bytes: PlainAge 11,880; ArmAge 48,712;
MixedRace 250,660; SeparateVisits 443,172; Weave 443,056;
Context 1,548,469. Not peak process memory. Weave jumps 80,808 →
290,972 bytes on indexing step 128. Marker pairs grow quadratically
to 120; the number of current addresses is not capped. Check larger
streams before accepting this cost.

**Freeze this version** before an independently specified open
challenge. Test a real change of cue grammar and a delayed consequence,
not just more of the single-signal worlds. Keep a simpler alternative
if one part of the mechanism accounts for the same result.

## P22 · which part of the plan was worth buying?

19:57 UTC. [Factorial check](parts.py) **only on the exposed P21
cases**. Frozen Weave and SeparateVisits have both or neither
of two features. Complete the square: actual preceding command on
this word vs only on matching markers; average future return across
marker frequencies vs assume the next marker stays the same. Also
evaluate a fixed command inside the two-visit forecast before knowing
that next marker (max of means rather than mean of maxima). No
obligation to carry it out. Match all 192 repeated endpoint histories.

- Prediction: the **actual predecessor** adds ≥3 on Joint late income
  for both assumptions about the next sign. Conditioned on this past,
  predicting the next sign to be the current one comes within 2 of
  averaging the best future values. If that holds and it loses ≤2
  on controls, keep this simpler horizon for comparison. Averaging
  **before** choosing a future action should hurt by ≥3 vs Weave.
  Check paired ±2SE, all probe successes and paid traces;
  count how often changes are inert. This is a decomposition, not
  independent validation.
- Costs: `transfer.study parts checked`, 600 s. The original
  Weave is already frozen as the primary actor for a separate outside
  challenge; no update in this comparison changes its selection.
  An independent designer was asked at 19:56 UTC for an open case
  from the stream interface and capability question **without**
  reading these designs or results. Its eventual tests are not
  sealed or access-controlled. If unavailable, say so rather than
  replacing them with a self-chosen case.

### P22 decision · 20:00 UTC

**The observed predecessor pays. The full continuation forecast
is not necessary for the mean gain here.** [Results](results/parts.json),
[cost](results/parts-cost.json), revision
`6fecaf3f5e67d151eb5979998b77788ee02d17bd`. 480 lives, 766,820
paid actions, 6,420 shadow steps. 720 prefix comparisons; 60 repeats
(93,380 paid actions). All 192 earlier endpoint tapes and probe sets
matched across 306,728 paid steps. 11.76 wall, 68.38 child CPU seconds.

| Previous command | Next sign in plan | Late Joint | Full / 24 |
|---|---|---:|---:|
| Same sign only | Current (SeparateVisits) | 48.97 | 0 |
| Same sign only | Average best responses (LocalPast) | 48.82 | 0 |
| Actual | Current (CurrentMarker) | 55.85 | 10 |
| Actual | Average best responses (Weave) | 55.92 | 14 |
| Actual | Choose before reading (BeforeReading) | 53.74 | 5 |

Effect of actual predecessor +6.88 [5.86,7.89] with fixed future
marker, +7.11 [6.53,7.69] with averaging. Weave vs CurrentMarker
**+0.08 [−0.98,1.14]**, despite 3,187 different actions on 24/24
Joint tapes. Controls within 0.16 between them. The 14 vs 10 probe
difference has a descriptive paired interval spanning zero
(−10.1 to +43.4 pp). The expected ≥3 cost of choosing before reading
also missed: 2.18 [1.29,3.07]. Late means in Prepare were identical,
but not every action was: e.g. 385 differences on 5 of 24 histories
between Weave and CurrentMarker, including non-target actions.

**Revise the P21 interpretation:** +6.95 vs the original strongest
alternative is reproducible, not an advantage over every plausible
simplification. Retain CurrentMarker as a simple comparison. Do
not optimize on these tapes. The prior commitment to test Weave as
originally frozen stands. Next expose which of two consecutive
earlier cues matters and when the bill is delivered.
