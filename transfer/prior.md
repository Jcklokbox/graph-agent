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

## P9 · what is missing at the instant of purchase?

Open diagnostic on the same six exposed service calendars, unchanged
prices, both target assignments and weights. [Hypotheses](direct.py).
Exact and Pool have the same direct-only renewal rule: estimate a new
value in each display, or one shared price. Projection is the strong
sensor-only rival already used by the books in town. It considers
subsets and signed action relationships, not just a single frame.
Keep Context and MutualFresh, check both against P8 by paid tapes.

- If Exact alone recovers ≥12 of the 19 missing cash points post-change,
  competing explanations of timing/history are a major obstruction.
  If Pool does so in noise but fails on sign, sharing is valuable but
  unconditional pooling is not the answer. Measure the direct payment
  gap to Projection on noise, sign and price.
- Tender is a diagnostic contest, not a final ensemble. Same learned
  trip and price ledger as MutualFresh. On each actual return, compare
  the pre-payment scores stored for the action actually taken. Each
  claimant (sensory estimate, immediate local, later local) receives
  credit for reducing squared error vs its own action-blind account.
  No reward for predicting a passive cue alone. Prefer the sensory
  estimate until a local quote earns the lead. A changed grouping may
  reindex bills but cannot claim retrospective forecasts.
- Before a larger study, require ≥12 cash points back post-change,
  within 1 overall and 1 on **each** noncash family's income and
  changed income against Context; protect stable overall within 1.
  Show the strongest rival even on a fail. Losses across timing and
  exposed cues call for a better discriminant, not a threshold sweep.
  These gates do not relax P8's veto on broader claims.

`transfer.study direct checked`, cap 900 s, site packages as in P8.
This combines a make and the prespecified action sample on one clean
verified snapshot, not an optional repeat selected after viewing.

### P9 decision · 18:20:43 UTC

**No Tender promotion.** [Outcomes](results/direct.json), [cost](results/direct-cost.json).
The same twelve overlapping Context and MutualFresh cells match P8
exactly on all 219,116 paid steps. Projection matched the informed
books on all cash choices and payments, not on all 22 tasks. Of
657,348 paid steps, 329,004 were regenerated. Two pricing passes.
Frozen at `781d7d4dcc13a9b6d28fb648f707842c7480f606`.

| Policy | Mean pay | Changed cash | Noise | Sign | Price | Changed travel | Mixed | ms/tick |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Context | 56.80 | 89.35 | 90.85 | 89.70 | 87.49 | 65.97 | 60.40 | .791 |
| MutualFresh | 54.34 | 70.35 | 67.16 | 69.17 | 74.73 | 62.94 | 58.40 | .092 |
| Exact | 54.54 | 75.69 | 73.19 | 74.83 | 79.03 | 63.17 | 56.88 | .010 |
| Pool | 53.54 | 85.45 | 91.12 | 77.33 | 87.89 | 59.94 | 54.44 | .010 |
| Projection | 55.48 | 89.17 | 90.96 | 87.17 | 89.38 | 63.29 | 58.75 | .258 |
| Tender | 55.82 | 85.83 | 87.07 | 83.19 | 87.23 | 61.81 | 57.87 | .368 |

All entries between mean and cost are changed-tail income. Exact
recovered **5.34**, not 12. On noise, same rule with complete sharing
gained **17.93** on Exact, but Pool lost 9.84 to Projection on sign
(and 17.44 in its stationary tail). Sharing paid observations across
the right readings matters; removing history alone is insufficient.
On six calendars, Tender −0.98 [−1.31,−0.65] vs Context. Recovered
15.48 on changed cash, but changed travel −4.16, mixed −2.54,
ordinary stable −0.91 (late stable −1.10). Do not call it broad.

[Instrumented replay](readcash.py): 18 changed cash cases. Direct
quote chosen 76.61%, current local 10.45%, delayed local 12.94%.
The improved action was taken 72.90%; the concurrent sensory quote
alone suggested it on 81.82% (average ties equally). Rejected an
unambiguous improvement on 9.78% of **all** choices while rescuing
it on only 0.85%. This checks the same paid sequence and forecasts
available before each payment; it is **not** an alternative rollout.
No tuning a margin on these cases.

Next: keep the original action and price machinery. Change the
address of the return without erasing raw readings, rather than
overriding one policy with a second policy. Test that this buys
something beyond the simpler table; one more failed design here
means pivot, not another scoring adjustment.

### P8–P9 retained evidence

Owner Library: `graph-agent-transfer-evidence-03.zip`, 683,641 bytes,
SHA-256 `69d061c4fd6602853dd7526dc7d1dbcc51233a59ee1e1492d05010fccd77f80a`.
187 hashed entries (yard, services and direct; see the included
manifest). Each cost receipt pins its own source. Tapes are optional:
the new summaries and all paid actions can be regenerated from Git.
