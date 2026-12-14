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

## P10 · keep the prices, change the address

A single change to Context's indexing, not a price contest between
complete agents. When a supported pairing appears in 64, 128 or
256 paid steps, represent a return by the common address. Keep the
side for conditional prices (all the P2 cuts), retain the full word
for ordinary sensory forecasts. The existing price, aging, route
and motion rules stay fixed. On reindexing retain the *actual* paid
action and its sensory comparator, not the action suggested under
the new description. Reconstruct the other internal estimates on
that paid prefix once; the reindexed route and cue scores are not
out-of-sample evidence. Do not spend the actor's future random
draws on replay. With no accepted pairing, the old policy must be
identical. [Bridge](bridge.py) and [invariants](test_bridge.py).

- P5, already exposed. Three regions × two calendars (0,1), early
  and lure. Axis: all four roles. Woven: joint. Compare Context,
  MutualFresh, Bridge and Veil (remove full readings only from the
  sensory account after pairing). Three isolated two-sided questions
  per steady nonconstant life for Bridge; stop before new payment.
  No claim of affine invariance: the ordinary sensor and marker
  orientation need not be invariant, unlike the smaller table.
- Require ≥75% retention in free, here and both joint conditions;
  in both joint conditions ≥20 pp ahead of Context; still within
  5 pp of Context; ≥60% on paired joint questions where *both*
  initial responses must be correct, not just different. Report
  delayed uptake, complete chains, income and per-step cost against
  the simpler table. Predict the latter remains faster and may
  remember better. Do not infer the raw sensor is necessary unless
  the paired ablation actually loses.
- Only if viable: verify P8 guards on the old paid panels before a
  bigger test. Otherwise stop this revision of the challenger and
  pursue the failed resource choice or a new type of alias. No
  threshold search. Full scientific qualification not attempted.
- `transfer.study bridge checked`, cap 1,500 s. Same exposure and
  reproducibility conditions as P5; three repeated task/calendars
  including both old-winner and third-winner assignments.

### P10 interruption · 18:29:45–18:30:02 UTC

Real loss of the executor connection. Registration and remote tip
`919056d43ec2c6da2b3de204426f13627785c924` survived. The local
launcher refused a missing end after job 22 began at 18:27:19 UTC.
209 of 240 cells remained; no score or end. Same boot, local elapsed
and UTC agreed. The inherited run lock was free at 18:30:43. External
confirmation: no second launch or delegation. The originals and
elapsed time are retained, not replaced with a successful receipt.

D15, SHA-256 `be909f41c25bb5998ff6cec6d7133b3718b7964a231985c31556c0163c20199e`
(external record of the fault and intended response, before code
changes). Preserve the same registered protocol and check the exact
lock `beffd9ca2fa89c774f36fd7fba906922b114fd05f29c5bc5dd72e5f015975a9d`.
After explicit reconciliation: new checked attempt for missing cells
only, plus one full action repeat (each cap 1,500 s). No new test
population. Restart unavailable if any active writer or mismatch.

### P10 decision · conditional 18:36:07 UTC, after recovery

[Outcomes](results/bridge.json) and [cost](results/bridge-cost.json).
Preregistered gates pass on these **exposed** calendars. Six matched
units, each averaging early and lure. Every nonconstant life matched
the proposed pairing; the constant controls abstained every time. Receipt of the full action
repeat is required below; the interrupted first attempt alone
would not qualify.

| Change | Context hold | MutualFresh | Veil | Bridge | Bridge Δ vs Context | Both correct |
|---|---:|---:|---:|---:|---:|---:|
| Constant | 87.50 | 92.67 | 87.50 | 87.50 | 0 | — |
| Irrelevant | 49.21 | 92.16 | 83.60 | 82.49 | +33.28 [28.52,38.04] | 32/36 |
| Current | 69.10 | 91.67 | 87.28 | 75.83 | +6.73 [−0.70,14.16] | 20/36 |
| Joint | 46.04 | 94.28 | 85.01 | 86.54 | +40.50 [34.99,46.01] | 28/36 |
| Joint, rewired | 49.53 | 94.28 | 88.35 | 85.19 | +35.66 [27.47,43.85] | 26/36 |

Hold is steady accuracy in the tail, %. Δ bounds are descriptive
paired ±2SE. Last column: three separate two-sided questions per
steady case, Bridge only. **Current** barely cleared the hold
guard and the raw sensory account was not needed here. Veil did
better on current; keeping the fine reading for conditional prices
is different from keeping it for the ordinary sensory predictor.

- On Joint, Bridge took up the new offer 69.51% vs 17.73% for
  MutualFresh. After a change of wiring: 71.67% vs the same 17.73%.
  Joint full chains, Context/table/Bridge/Veil: 1/2/5/5 out of 12,
  rewired 0/2/8/9. No claim of wire invariance: **zero** of twelve
  paid twin tapes matched for Bridge or Veil, all twelve for the
  simpler table.
- The table still held better, and *earned more*: Joint
  51.51/100 vs 51.14 for Bridge (Context 49.42). It tried the
  target later (28.58 vs 9.92 missed opportunities). On free the
  same tradeoff: use 21.15 vs 71.03, chains 0 vs 6, pay 51.41 vs
  50.85. Neither pay nor a fast first try alone is the capability.
- Verify the old paid panels next. Keep both variants as experimental
  diagnostics. Do not change the current role threshold retrospectively.

### P10 recovery receipt · 18:39:53 UTC

On `60a5768b6ac5fed513ae2f3566628ed929f2cf2b` no study source or
input changed. The prior 209 matching cases (447,640 ticks) repriced
in 0.676 CPU seconds on a separate check. The interrupted attempt
had at least 145.23 seconds to its latest file and no writer at
204.72 seconds; CPU and exact end unknown. No successful end added.
External reconciliation SHA-256:
`aa70e8cffa6a2fb69cb47c99ac3fccf12b19eee7348cf5ceee3416912dc0cec7`.
The live clock continued. A new charge made only 31 missing cells,
rechecked the scheduled 60 and repriced all twice (95.15 s).
**Every** action and pre-payment pair regenerated in the next charge
(187.49 s; 240 cells, 530,720 paid ticks). Same summary
SHA-256 `91a185124c9a92da605c5c2d9328ec442ee52b0003cb09d8cca9fdc328faca87`.
Per-step CPU on the latter, including harness work but excluding the
timed interventions: Context 1.482, MutualFresh 0.153,
Bridge 2.885, Veil 2.807 ms. The interrupted subset's
make cost is not a fair speed comparison.

### P10b · old panels are a veto, not a showcase

On the exact P8 populations compare the unchanged Context control,
Bridge and Veil. Compare every paid action, not only the income
and coverage (including the seven Field checks). Count even
temporarily different histories. Against Context: no lost Field
capability; at most 1 point/100 lost overall or in each of the five
older service families (income and changed-tail income); at most
1 point/100 lost overall or per family in stationary tails.
No threshold search. Identity on these exposed histories would
mean only **no measured interference**: the pair selector may
simply never activate outside the artificial doubled alphabets.
Read back the choice of address rather than inferring it from a
tie in earnings. Alternation on resource remains a separate test.
There is a strong null: under the coding threshold the minimum
search fee at ranks 1–3 is 1, 3, 0.6 respectively (>0.1). Rank
4 can clear it only with all eight words paired. This follows by
checking the most favorable even match count for each support size
in `expected_directions`. No raw three-sensor panel can demonstrate
accepting the *right* pairing. Same site-package environment as P8. Two sequential fixed charges
`transfer.study oldfield checked` then `oldtown checked`, caps 600
and 900 s. Do not retry the science selectively.

### P10b decision · 18:43:15 UTC, verified 18:43:26

**All old guards pass; no evidence of transfer.**
[Field](results/oldfield.json) and [cost](results/oldfield-cost.json);
[services](results/oldtown.json) and [cost](results/oldtown-cost.json).
Pinned at `438e7625a9533bbdbf3586c5997e251c78943ce5`.
The Field comparison covered 69,120 paid steps, 17,280 repeated;
services 328,674 paid steps, 164,502 repeated; repriced twice.
Across the 12 bundles and six calendars, Context exactly reproduced
P8. Both Bridge and Veil reproduced Context on **every** one of
132,598 steps each. Field 68.116, 6/7 (no resource), services
56.799, changed 65.512, late stable 55.100. All task tapes equal.

The change of address fired in **0 of 180** Field lives and
**0 of 252** service lives per candidate. This comparison could
reveal collateral damage, not whether an active merge was wise.
Those narrow alphabets were poor tests of an erroneous merger.
No additional runs on the same old alphabets to estimate the
benefit of this mechanism.

Next: let the very same sensor pair identify either two readings of
one thing or two different memories. Present unrelated opportunities
in between. Disagree on the required action while paying on exactly
the same timetable. Test a simple last-event notebook against both
the old controller and the new indexing rule. Keep the separate
hidden-payoff question about a sequence, not just a single command.

### P10–P10b retained evidence

Owner Library: `graph-agent-transfer-evidence-04.zip`, 477,056 bytes,
SHA-256 `43cf41fa4960328e8e627e5c5f90b41deec5439d9c9689fc58574809b1debb8f`.
301 hashed entries. The bridge lock and summary were identical on
registration and recovery. Use the complete repeat's source in the
manifest to regenerate bridge, and the indicated source for the
two older panels.
