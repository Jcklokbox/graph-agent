# One proposal, two cues and a delayed bill

[Current record](README.md)

## P27 · delivery to another address

[New open Parcel](parcel.py) tests the same distinction under a
stronger complication. Keep Grove's paired restoration schedule:
on the 256–320 target visits, prepare at 25; the appropriate harvest
then pays 95 (45 without preparation), all wrong harvests 5. Full
command remapping, anonymous sensors, random payment index, exact /
binary / three-coin bills, unrelated shops and neutral distractors.
Two earlier cues in a trip, identical before halfway, then independent.
Either the first or the last controls the harvest. **That choice
alone** is unidentifiable until the first distinguishing action and
actual receipt. A correct response after that point is adaptation,
not knowing the answer beforehand. Now/Later also moves both the
meter and the real coin between the target and an unnamed later word
after 1–3 paid actions. For any fixed action string each cycle pays
exactly the same in either timing. Test this separately.

Primary learner [Stamp](stamp.py). At each raw address the past
transaction covers the immediate bill and one candidate bill per
other word whose first occurrence has been seen on every complete
trip to date (64 ticks max). Forecast each **separate** receipt
from the departure action on a held-back step, charge order search
as in Weave, and require an extra log(number of candidates) before
switching from immediate. Price and predict the next visit only from
one source. The cells use both the previous command and a selected
order of earlier observations. First vs last is another prequential
competition, evaluating both orderings only when both words have
occurred since the last visit. No clock or task labels. These are
working predictors, not proof of causality; they can miscredit
downstream opportunities. The statistical cost of late activation,
spurious transfer and intervention expense all count.

Compare Weave (also a parity check for disabling both additions),
NoSlip (only local bill), NoEarly (latest only), Induct, Dictate
and Context. 8 calendars × three layouts × four laws. Check all
six paired observational prefixes and all paid charges, repeat
actions on the mandatory sample. Require per timing and order:

* +5 cents late target purchase vs Weave for both delayed cases,
  ≤3 lost for immediate. On each delayed law also beat the strongest
  non-Stamp-family reference; retain other shops within 5 of Weave.
* A complementary advantage must be **used**: +3 on First Later vs
  NoEarly; +3 in both Later laws vs NoSlip. Check selected bill and
  selected order as usage diagnostics, not as the score.
* At least 12/24 complete switch sets **each law**. In the last 32
  visits fork the first available and first depleted state, all four
  earlier cue combinations each, sham included. Before any new target
  bill require the instructed harvest in both available conflicts and
  matches, restoration in all depleted branches. Missing state fails.
  Check post-onset, full-life and measured per-step costs separately.

Failing a clause precludes a joint success. Always report localized
gains, evidence against the behavioral explanation and a competing
simpler account. No grid search. `transfer.study parcel checked`,
cap 1,800 s. Discriminate a missing edge from missing adaptation or
wrong incentives before adding capacity.

### P27 · strong receipt and order result, joint criterion missed

20:20 UTC. Late target cents / complete paired interventions (out of
24), in the four simultaneous requirements. All 24 of both states
were reached by Stamp in each law. In First Now the count was
**11**, not 12. No joint pass.

| Method | First now | Last now | First later | Last later |
|---|---:|---:|---:|---:|
| Stamp | 56.15 / 11 | 56.04 / 13 | 56.32 / 16 | 56.54 / 17 |
| Weave | 45.10 / 0 | 56.02 / 11 | 30.36 / 0 | 31.09 / 0 |
| NoSlip | 56.46 / 10 | 55.89 / 13 | 30.96 / 0 | 31.35 / 0 |
| NoEarly | 44.65 / 0 | 55.68 / 9 | 44.30 / 0 | 56.14 / 12 |
| Induct | 35.66 / 0 | 43.98 / 0 | 28.59 / 0 | 29.74 / 0 |
| Dictate | 35.45 / 0 | 43.96 / 0 | 29.08 / 0 | 29.90 / 0 |
| Context | 33.54 / 0 | 32.87 / 0 | 28.18 / 0 | 28.19 / 0 |

Paired vs Weave +11.05 [9.32,12.77], +0.02 [−0.52,0.56],
+25.96 [24.36,27.56], +25.45 [24.06,26.84]; other shops
−0.17 [−0.64,0.30]. First Later vs NoEarly +12.01 [10.51,13.51];
vs NoSlip +25.35. Last Later vs NoSlip +25.19. But Last Later vs
NoEarly only +0.40 [−0.11,0.90]. Stamp selected the true bill on
**all** late target visits, literal pair in the right order 100,
100, 100 and 98.57%. First Now probe **22/24** available vs **13/24**
depleted. In that law neither the missing slip nor missing cue is
an adequate explanation. Delayed warm 51.51 vs immediate 55.36.
First distinguishing evidence after mean 2.21 and 2.96 target
opportunities respectively. Late conflict accuracy 83–86% in Stamp;
all-step realized income **52.41 vs 51.41** Weave, not a 25-point
overall gain. 672 lives, 1,944,012 paid steps, 31,512 probe calls,
1,008 paired prefix checks, 84 repeats, wall 128.67 s CPU 734.44 s.
Stamp 0.152 vs Weave 0.072, Context 1.335 CPU ms/step including
bookkeeping. [Receipt](results/parcel-cost.json).

Disentangle a stale price, a bad transition model and the price
of exploration at the **same paid states** before changing the
algorithm. Keep the following other question separate.

## P29 · diagnostic of the actual decisions

P26–27 raw tapes: owner Library `graph-agent-transfer-evidence-11.zip`,
2352024 bytes, SHA-256
`bfd0e44fdbcd3a77fe0ba8abc7a22fb43493d726d0f1d15ddb48f2881ad9d7ac`.

Reconstruct all 96 P27 Stamp histories and every branch, require
exact agreement on commands, charges, grades, diagnostics and true
previous purchase. On the **same** probe copy only after the actual
choice, without accepting new evidence, compare six choices:

* Actual; quiet (remove only explicit age); greedy (remove both age
  and future); price (quiet, true current price but estimated future);
  follow (quiet, estimated current price but perfect next-visit
  continuation); price_age (true current price and age, estimated
  future). The last three are scorer-only diagnoses. Same tie coin.
* If quiet fixes most mistakes without changing history, test the
  **cost of information** next; if only the exact-current or exact-
  future fixes most, inspect that estimator. Otherwise retain
  uncertainty. A one-choice calculation is not a new whole policy,
  and cannot show that learning without exploration would work.
  `transfer.auditparcel` reads the P27 folder, not a new test.
  Cap 300 s. Escalate only on a distinction with a concrete next use.

### P29 · answer at 20:25 UTC

Using [the same 96 paid states and all switches](results/dissection.json)
as P27 (277,716 paid and 4,568 extra probe calls, wall 15.41 s CPU
59.45 s): actual 57/96 full sets. Quiet **50**, greedy **0**,
true current price with estimated future **94**, same with age **95**,
estimated price with true next best **81**. On First Now: 11 → 10,
0, 23, 24, 17 respectively. Quiet repaired 10 branch choices but
broke 12. Accurate immediate prices with the age term repaired all
32 and broke zero in First Now. Greedy without age obtained every
available set on every law, but **zero** depleted sets. Forecast is
needed, but removing exploration right now is not the leading repair.
Investigate a better **pooled estimate of the current charge** at
sparsely sampled transitions, not a change to the evaluation action.
Informed alternatives never entered training. A wrong price can
matter even if precisely the correct receipt was selected.

## P31 · a second discount for an old transition

Same 96 exposed Parcel cases per method. On the depleted visit,
some harvest commands have mostly been bought while ripe. A rare
paid transition to harvest, even a known bad one, gradually borrows
the average harvest price again. A different mechanism already
puts a bonus on trying an old arm. The overdue conditional price
is the object of the test, not all forgetting or all exploration.

[Hold](carry.py) changes one read. Keep the same pooled rate and one
unit of that rate as a prior. Keep all observed transitions, the
adaptive row update and the age invitation, but do not interpolate
that shrunken transition estimate toward the pooled rate a second
time during inactivity. Use for immediate quotes (HoldNow), future
quotes (HoldNext), or both (Hold = sustain). Original Stamp unchanged
in behavior; its receipt account factory is now injectable. Check
exact old histories, same prompts, probes and quotes.

Preregister HoldNow as the direct test. Require at least 12/24
complete sets on each law, at least 12 extra sets overall and no
loss above 2 cents on a late target or unrelated shops under any
law. Compare the amount explained by HoldNext and the interaction
in Hold, without choosing a new primary. A miss with strong local
evidence can justify a different test; no further attempts on this
threshold. If useful, ask what happens when **the transition itself
changes**, before calling this a general repair. `transfer.study press
checked`, cap 900 s.

### P31 · immediate quotes are not enough · 20:35 UTC

| Read | Full sets of 24: First now / Last now / First later / Last later | Late target (cents), same order |
|---|---:|---|
| Stamp | 11 / 13 / 16 / 17 | 56.15 / 56.04 / 56.32 / 56.54 |
| HoldNow | 13 / 12 / 10 / 12 | 57.47 / 57.19 / 57.05 / 56.93 |
| HoldNext | 17 / 14 / 19 / 14 | 56.54 / 56.51 / 56.26 / 56.02 |
| Hold | 17 / 20 / 21 / 22 | 58.01 / 58.37 / 58.46 / 58.72 |

**Reject the primary.** Even though every mean late income improved
on the target, HoldNow solved only 47 sets vs 57. Holding both reads
solved 80 and raised late income by 1.86 to 2.32 cents. This is more
than the sum of the two changes in each law. In unrelated shops Hold
lost 0.33 cents. Whole-life 52.61 vs 52.52 expected, 52.54 vs 52.41
realized. Small and exposed. All 96 repeated Stamp histories matched
over 277,716 steps. 384 lives, 48 repeats, 46.10 s wall, 272.18 CPU s.

Private open P28/P30 tapes: owner Library
`graph-agent-transfer-evidence-12.zip` (3,507,253 bytes, SHA-256
`a3b1acf777086d925c0c3b584e51212c4caeb7731b0672e0feaf1046481ba08e`).

## P32 · when the very same transition changes

[Rotation](rotation.py) supplies new anonymous codes, draw and action
permutations. Same physical economics as Parcel with **delayed**
billing, but both early and late events can disagree from birth.
Within each layout and calendar, First and Last name the relevant
event, hidden from the learner. Four matched trajectories per task.
Live needs the restoring action throughout. Free pays 95 on a good
harvest regardless of restoration. Onset starts Free and changes to
Live halfway; Release does the opposite. Keep the disjoint shop
readings and actual bills. Each purchase until a payment distinguishes
its law from the other must match. Do not drop calendars without
evidence. For Free and Release only the ripe state exists at the end.

Primary: Hold (sustain) vs Stamp. HoldNow and HoldNext retained as
secondary comparisons. All four unchanged. No selecting a fresh
best condition between laws. Average First and Last within each
calendar, then the three regions equally. Compare target income
over the first 32 opportunities, the entire post-change phase, last
64, terminal probes and untouched shops. Require no loss greater
than 2 against Stamp in any post-change phase, across the first 32
of each change too. To call it better, require ≥2 cents in both
Live and Onset post phases with both paired descriptive intervals
strictly positive. If a conflict between safety and retention
persists, use it to test a feedback rule, not to lower the hurdle.
`transfer.study rotate checked`, cap 1,200 s.

### P32 · do not keep the sharper prices unconditionally · 20:39 UTC

24 paired calendars. A first/last pair on each, not 48 independent
estimates. Post-change expected cents on the target:

| Method | Live | Free | Onset | Release |
|---|---:|---:|---:|---:|
| Stamp | 55.59 | 93.67 | 46.87 | 90.54 |
| Hold | 57.71 | 93.85 | 46.46 | 77.19 |
| HoldNow | 56.83 | 93.93 | 46.77 | 85.56 |
| HoldNext | 56.77 | 93.72 | 46.65 | 89.16 |

Hold vs Stamp +2.12 [1.79,2.45] Live, −0.41 [−0.96,0.15] Onset
and **−13.35 [−15.62,−11.08]** Release. Even the first 32 on
Release lost 11.60 cents. Complete intervention sets of 48:
40/47/4/34 vs Stamp 32/47/4/48. Late Release loss was concentrated
in coin and four, not scale. Whole-life mean across all conditions
54.01 vs 54.27, different shops −1.04.

After Release the first bill distinguishing the two laws arrived at
median index 14 with Hold vs 5.5, zero-based and censored at the
remaining horizon (4/48 without a different bill vs zero). In 5 of
the 19 low late incomes (<80) this first bill already arrived before
index 8. Onset gave different bills immediately on 44/48 and within
eight on **all** yet only 4 full probes in each method. These are
diagnostics of available information, not a diagnosis of internal
belief. One different coin is not a verified change. Test the price
of obtaining another, and whether a renewed transition can be learned
without deleting the marker or guessing a period.

[Summary](results/rotate.json) · [cost](results/rotate-cost.json).
768 lives, 2,130,048 steps, 48 action repeats, 1,152 paired-history
checks. 86.12 s wall and 512.92 CPU s.

Private P31–32 open tapes: owner Library
`graph-agent-transfer-evidence-13.zip`, 2,621,350 bytes, SHA-256
`f4486e524aba2631d8e5cf81379e63b48143f5ce8f3bf98cd5c43241a48f3edd`.
