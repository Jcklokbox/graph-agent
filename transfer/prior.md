# Regressions against older skills

## P8 · what survived outside Mirror?

Open regression only. Check both late successes and the cost of deficits
away from the development puzzle before adding another mechanism.
[Evaluator adapter](yard.py). No new secret tests. All gains and losses
are descriptive; no tuning and then relabeling these cases as unseen.

1. Field Panel 1.0, all 12 old `first` bundles, 15 lives × 128 steps
   per bundle. Use its actual seven checks, controls and adjustment.
   Recompute the published default and TwoStep; require equality with
   their earlier summary including all 12 rewards and default split
   counts. Inspect every tape and repeat all methods on three bundles.
2. Six exposed 22-service calendars from the prior experiment, indices
   260,261 in each of three areas. Keep the original three-way weighting
   (three street groups equally weighted within town), report prices,
   stable vs changed and each task. Use the strong panel-informed relay
   of three notebooks here; repeat all methods on three calendars
   covering the two target assignments. This is not a new 13-test run.
3. Same unmodified learner per policy across services: Context (study
   anchor), default Agent, Patient, PatientFresh, Both and P7's two
   shared-event variants. One simple rival specific to each panel.
   The 13 implementation files behind the default match the product
   anchor byte for byte; the research wrapper imports the same
   `graph_agent.agent.Agent` lazily. No replacement.
4. Predict that late cycle gains will not protect immediate choices
   and established navigation. Veto generalization for a loss >1 per
   100 ticks vs Context on either panel or any of the five service
   families (earned or post-change), or any prior Field capability
   lost. Distinguish missing skills from a low-power failed check;
   show effect sizes, not just votes. If vetoed, select the largest
   actionable contrast with its stronger rival, not more variants
   of the same reversal puzzle.

Pinned environment: CPython 3.11.18, numpy 2.4.6, numba 0.68.1,
llvmlite 0.50.0. Use the environment with site packages enabled for
both studies: `PYTHONPATH=development python -B -m transfer.study
yard make` then `yard sample`; same for `services`. Caps in seconds
1,200/600 and 1,800/900. Approximate CPU/tick includes any worker
startup and compilation within cell generation, not warmed inference.
Abort the sequel on a release or accounting disagreement.

### P8 decision · 18:09:53 UTC conditional, verified 18:11:30

**Veto.** The cheap table saved a skill in a new family, not the broad
policy. Both panels used `874c3c3f3a0ae5da4789db769f03efb8a5f99746`.
[Field](results/yard.json) [cost](results/yard-cost.json) ·
[Services](results/services.json) [cost](results/services-cost.json).
The revised table with a common marker and separate prices (MutualFresh)
reproduced PatientFresh **action for action** in both panels. There is
no evidence for an added benefit of its split from these cases.

| Policy | Field pay | Skills | Services pay | Changed | Cash changed | Lamp pay |
|---|---:|---:|---:|---:|---:|---:|
| Product | 54.85 | 0/7 | 50.18 | 58.05 | 67.05 | 49.04 |
| Context | 68.12 | 6/7 | 56.80 | 65.51 | 89.35 | 51.16 |
| Patient | 67.53 | 5/7 | 54.08 | 61.25 | 70.38 | 51.63 |
| Both | 67.65 | 6/7 | 54.06 | 61.64 | 71.93 | 51.54 |
| MutualRecent | 67.93 | 6/7 | 54.20 | 61.66 | 71.19 | 51.62 |
| MutualFresh / PatientFresh | 67.70 | 6/7 | 54.34 | 61.75 | 70.35 | 51.73 |
| TwoStep / informed books | 64.38 | 4/7 | 55.88 | 64.15 | 89.17 | 50.35 |

- Field: 184,320 actions on 12 bundles, 46,080 repeated. MutualFresh
  vs Context: −0.417 [−1.195,+0.362] pay. Both passed the same six,
  yet on **resource** Context changed commands on 76.82% vs 14.84%
  challenged visits. Context failed acquisition (59.90%). MutualFresh
  failed four checks but followed the profitable constant when the
  need to alternate vanished (94.01 vs 76.56%). One verdict masks
  two different behaviors. Short input alone is not the whole problem:
  the benefit of a costly action may arrive on the next visit.
- Six exposed service calendars: 876,464 ticks, 438,672 repeated. MutualFresh vs Context
  −2.457 [−2.701,−2.213], with +0.57 on Lamp but −10.27 on cash and
  **−19.00** on cash after improvement. 0.078 vs 0.742 ms/tick including
  harness overhead, product 4.36. Speed did not buy breadth.
- [Where did it lose?](cash.py) Across 18 cash cases the improved
  choice was made 30.19% by MutualFresh vs 84.10% by Context. Of 100
  affected visits, misses before the first differing bill cost only
  3.90 vs 9.48. After it, losses on displays where the improved item
  had not been bought since the change were **37.44 vs 3.89**; even on
  displays where it had, **28.47 vs 2.52**. Informed books: target
  83.92, misses 14.02 / 1.15 / 0.91. These are counts per 100 visits,
  not a claim that one noisy bill should identify a change.
- [Cross-check](history.py): using the historical evidence ZIP in
  [Recovery](../docs/RECOVERY.md), exact agreement with every old
  default and TwoStep action, reward and counter (46,080 ticks), and
  all old Context and book tapes on these six calendars (219,116).
  No need to distribute that ZIP to reproduce the new comparisons.

Pursue the **larger paid loss** first. Test the direct-price account,
not more tests of the dormant arm. Keep own-action carry and the
nonlinear [return clues](roles.md)
open. No qualification or replacement.
