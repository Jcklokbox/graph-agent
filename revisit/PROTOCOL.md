# Which previously bad option is worth another paid check?

**Revisit 1.0, frozen before seeing the three scored cohorts.** One local
actor, no task label or hidden clock. This is a new test, not a new
denominator for Field Panel 1.0. No automatic promotion.

## Decision

An equal mixture of nine scenarios, three independently generated
populations and two equally likely branches. A check costs exactly one
ordinary choice. Count all real rewards including learning, unrelated
jobs and mistakes. Compare each fixed actor on **the same schedules**.
Do not pick a rival per world, use a counterfactual reward as input,
discard runs where the old habit never formed, or select a favorable seed.

The registered **payout and safety** gate requires, against *every* fixed
rival below:

* Mean lifetime advantage at least **+0.50 actual rewards per 100** and
  lower bound above zero. The lifetime difference must also be positive
  in **each** population. Average the two branches equally, then the
  nine scenarios, bundles and populations equally.
* Positive mean difference on the improved branch **after** the hidden
  change. Show setup separately: winning only before the switch is not enough.
* On unchanged twins, both whole life and after the (unused) boundary,
  lower bounds above **−1.00 reward/100**. A full point of rent just for
  checking is material. Show individual scenarios as well; this is a
  population guarantee, not uniform dominance in every niche.

Use paired differences of **whole bundles** (nine pairs in each),
stratified by population. SE = sqrt(sum of sample variances divided by
64) / 3. Approximate 95% descriptive intervals use ±2 SE. For the three
lower-bound tests per rival subtract 3.5 SE, a conservative one-sided
Bonferroni margin across 45 comparisons (t approximation with at least
63 residual degrees of freedom). These intervals concern fresh draws
from these generators, not the distribution of all possible worlds.

**Behavioral checks**, also required for the milestone:

1. Plain, unmarked case: ≥70% old habit at acquisition, ≥75% held in
   steady controls, ≥60% use of the newly good alternative and ≥40 pp
   difference in its use vs the unchanged twin. In ≥60% of pairs the
   first paid test occurs within the first third of the remaining time.
2. In tariff, the challenger can improve in both conditions. *Before*
   any switch, attempts as a fraction of available visits must be more
   frequent in cheap conditions by at least 5 pp, with a positive
   descriptive lower bound. This is sensitivity to price, not proof
   of optimal timing.
3. Return: ≥70% acquisition and ≥70% adherence on each branch. The
   unchanged strategy is alternation, not taking by default.
4. Across the nine situations the actor must beat the same model with
   both clock mechanisms removed in post-change reward and in
   changed-minus-unchanged use of the new winner.

Report any failure, including when a gain in the mixture is not a
gain in the six current-frame cases (plain through local), or when a
more specialized notebook wins a scenario. Do not equate any result
to a percentage of intelligence. Exposed mixed and previous panel
numbers audit retention and are never confirmation here.

## Encounters

All rates below are sampled independently of the policy and held fixed
within each condition unless the inferior action alone improves.
Unless stated otherwise, incumbent p ∈ [.49,.77], challenger q ∈
[.10,p−.10], improved r ∈ [p+.09,.985], uniform within each range.
Random action labels, sensor permutation and polarity per life. At time
t only three anonymous bits and the previous binary payout (.5 at
start) are visible. One step, then one real outcome and learn, no
reset at the boundary. The last observation repeats the last frame
and contains the last reward. No introspection in scoring.

* **plain**: same frame always. **flicker**: irrelevant changing frame.
* **bit**, **pair**: incumbent identity depends on a visible bit or
  the parity of two. Only one randomly chosen condition can improve.
* **tariff**, **local**: challenger initially constant. The same
  incumbent pays .40–.55 in cheap windows, .70–.80 otherwise. q ∈
  [.10, cheap−.10], r ∈ [expensive+.09,.985]. One visible bit
  determines the price. Improvement covers both conditions in tariff
  but only one randomly chosen condition in local.
* **echo**: an earlier bit determines the incumbent at a later,
  visually identical destination. Both inferior conditional choices
  can improve. Cue and intervening jobs are paid fair coins.
* **return**: collecting pays .84–.98 after rest or initially, resting
  pays .18–.31. Taking again earns .26 through min(.49, average of
  rich and rest minus .08). Alternation therefore beats either fixed
  action. Only taking twice can improve: the toll vanishes. A paid
  fair-coin job precedes a visit with probability 1/3 throughout.
* **market**: a silent plain site is interleaved with a separate
  lasting memory task (.83/.17), cue and unrelated paid jobs.

| Population | Real choices per life | Cut (inclusive) | Signal run | Cheap per 8 | Extra jobs after cue | Coin coupling between actions |
| --- | ---: | --- | ---: | ---: | --- | --- |
| reed | 160 | 48–96 | 1 | 3 | 0–1 | common |
| stone | 224 | 67–156 | 2 | 4 | 0–2 | independent |
| tide | 256 | 102–179 | 4 | 2 | 0–3 | independent |

Cut uniform in real steps, independent of the schedule. Repeated
shuffled eight-signal blocks (four of each except prices), each
signal repeated for the run length; nuisance bits independent.
End at the fixed horizon even if the last cue gets no answer.
64 independent bundle numbers 0..63 per population, 3,456 lives,
737,280 actual decisions **per actor**. Also show pooled raw rewards
so the effect of equal-population weighting is visible. Seeds are
SHA-256 of version, population, number, family and stream. An extra
practice population is excluded. No preselection on outcomes.

Matched branches have identical uniform coins per action and identical
policy random seeds; branches run independently. Replay checks actual
feedback and equality of actions up to and including the first time a
reward differs. The first paid probe is an attempt at the one option
whose payout could differ, even if its sampled reward is identical.
Delay is in real steps (zero if immediate) and censored at the end.
The acquisition fraction uses the last 12 target visits before the cut
(or all if fewer). Use and hold use every eligible visit after it. For
return this means *all* collection opportunities, not only those
created by choosing to take. Timely joint success = acquisition ≥75%,
probe within the first third, and both twins following the respective
new and old strategies ≥75% of their final 12 relevant visits.

## Fixed competition

1. Unedited research Renew (best old overall), Outcome and Effect from
   the five prior cycles. The installed default and v60 were not the
   strongest prototypes. Their older scores are not new head-to-head runs.
2. Twelve notebook controls: periodic 36 with recent 8 and follow-up
   after success, old discounted Thompson .95 and two-step table,
   Thompson .985, discounted mean .95 + .04√misses, Focused, Pick,
   all eight projection keys, separate keys per arm, earlier-event
   register, discounted transition planner (.75), and the candidate's
   own weighted sensor views alone. These settings are fixed from open
   development. None gets a hidden marker or free feedback.
3. Additional removals: no clock (price 0, retention 1), no bonus,
   no thinning of missed transitions, no local planning, no earlier cue,
   no pooling, no motion. Keep every result; never promote an ablation
   as if it were the registered candidate. The actual choice record
   and reward bits, not a self-reported score, are the evidence.
