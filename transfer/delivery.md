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
