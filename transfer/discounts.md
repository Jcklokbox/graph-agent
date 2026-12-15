# General or local corrections?

## P106 · two distinct ways not to lose an interaction

[Coherent](coherent.py) restricts the fitted alternative: at
coactivation either, both or neither contribution may reverse sign.
No fixed sign, direction or port. Fit two rather than four continuous
coefficients and charge log(4) for a reversal. This is an intentional
strong prior for the already exposed family. It could lose where
both prices merely shrink. Keep the same delay/gate search and
compare four alternatives sharing that search:

| Price | Last selected pair | Last eight selections |
|---|---|---|
| Continuous interaction | Joint | FlexibleList |
| Fixed magnitude, sign choice | Coherent | LongList |

The history here is of *questions*, not their old answers, one
entry per refit. Repeated selections spend repeated slots, and a
selected pair can outlive every observation that nominated it.
Re-estimate every pair on the same paid window. No change to
notice, physical, memory or timing rules. Require ≥65% late on
both laws, ≥10 pp over P100 Pocket on late Cross, retain the
controls: ≤5 pp vs Pocket lost in late Add, initial Add edits and
halves, single, final pre-cut and following cash scores. Prefer a
shorter successful list unless the longer one gains ≥5 pp; at
the same length prefer continuous amendment if within 3 pp on
late Cross of a passing restricted fit. Show where earlier prices
fail rather than claiming a generally superior method. Confirm
Joint matches P104. Then a different relation, not another search
on these schedules. Coherent checked, cap 1,200 s.

### P106 · both restrictions help on the exposed reversal · 02:48 UTC

[Coherent](results/coherent.json) at b89a986. 128 lives, 524,288
steps, 16 repeats. 32.26 s elapsed / 175.17 child CPU. Joint
matched all 32 P104 receipts. [Scores](results/coherent-matched.json).

| % | Late Add | Late Cross | Cash Cross | Initial Add edits |
|---|---:|---:|---:|---:|
| Joint | 86.52 | 63.96 | 85.24 | 93.75 |
| Coherent | 86.52 | 79.49 | 85.45 | 93.75 |
| FlexibleList | 87.40 | 79.49 | 84.99 | 93.75 |
| LongList | 87.40 | 86.33 | 85.40 | 93.75 |

**Pass for this family**; choose LongList by the announced
thresholds, not on grounds of general superiority. Over Pocket
late Cross +37.11 [33.43,40.79] pp, expected income +0.74
[0.59,0.89] per 100. All 16 schedules ≥65%. Over both remaining
successful versions +6.84 pp; ranges [−0.80,14.47] vs Coherent and
[2.01,11.66] vs FlexibleList. No loss on the earlier controls.
Still **6.25%** on first Cross edits: good additive transfer has
the exact opposing cost, and no role tells this learner which
law will hold. The final choice has a strong bias for one of the
four constant-magnitude combinations. Do not carry over exposure
claims from a direct comparison on already seen worlds.

## P107 · can changing a price teach a second, unseen combination?

An earlier external challenge: maybe adding quotes is useful
but only the summed form was provided. Learn an interaction from
some natural payouts, then try it where it has not yet been paid.
Do not count guesses before information. This still uses the **same
two gates**, not a new commodity, an unseen sensor set or a newly
invented concept. The transfer is to a new relation between
arguments of these gates.

[Second invitation](lesson.py). New stream draws. Separate
premiums as in P100, then 128 opportunities to have both, but
only with the two instructions equal (or only opposed). The worker
still decides which meetings occur. The first actual offer with
the other relative polarity then tests generalization. No signal
of either boundary. The later opportunities include both kinds.
Two orderings of 3/11 and 16 matched schedules, both training
directions per schedule. Distinct regimes:

* Add: always sum the two original prices.
* Cross: the first contribution reverses whenever both apply.
* Local: reverse only for the familiar relation. Matched to
  Cross through the first receipt that can reveal the new rule.
  Winning on the new Cross case costs exactly as much on Local
  before that information. Enforce that bound, do not claim
  to have picked the right law in advance.

Compare Pocket, LongList and [LocalPrice](limited.py). Same
search and split estimate as LongList; withhold the amendment
outside the relative polarities actually activated in its paid
window. Also withdraw it just at the final choice in copies of
the **same** real LongList state. This same-state withdrawal
keeps history, coins and coefficient estimates even if competing
policies led to different experiences.

Score the 16 unfamiliar and 16 familiar edits at that first
new ticket, and eight single-service controls, as in P100. Do
not call 16 copies independent. Require ≥65% on old and new,
on both halves of new (fresh and stored), and on the last 64
actual invitations, on Add and Cross. Require ≥10 pp on the
new Cross relation over both local controls, ≤5 pp loss on
old Cross vs the same-state control and on singles vs Pocket.
Report both training directions, actual first choices and
last 32 offers of each relation. Check earlier controls and
realized income. Local late ≥65% separately for recovery, not
a condition for fixed-law extrapolation. A preference for
equal-magnitude reversal would remain a strong prior about the
task. No unlabelled successes. Lesson checked, cap 1,200 s.

### P107 · the correction itself travelled once · 02:51 UTC

[Lesson](results/lesson.json), 6494a73. 288 lives (1,511,424
paid decisions), 18 repeats, 100.79 s elapsed / 570.78 child CPU.
Cross and Local matched through 389,306 commands and 7,680
edit answers in all 96 pairs. [Calendar scores](results/lesson-matched.json).
LongList, %; 32 cases per law, 16 schedule clusters:

| Law | Real first | Old relation | New relation | New withheld | Single | Late 64 |
|---|---:|---:|---:|---:|---:|---:|
| Add | 87.50 | 87.50 | 87.50 | 87.50 | 87.50 | 88.77 |
| Cross | 81.25 | 84.38 | 84.38 | 15.62 | 87.50 | 85.40 |
| Local | 18.75 | 84.38 | 15.62 | 84.38 | 87.50 | 49.76 |

**Pass on the two fixed laws**. Both halves of the new relation
had the reported same mean, old untouched by withdrawal. On Cross
+68.75 [45.85,91.65] pp on the unseen relation vs both local
controls. Same-polarity training opened 36.38/128 meetings;
new 87.50%. Opposed training opened 73.50; new 81.25%. All 32
edits right on 22/32 paired Cross cases, no complete success for
LocalPrice. The old and new tail 32/32 means respectively:
Add 88.67/88.67, Cross 85.35/85.35, Local 57.23/43.16.
LocalPrice paid histories already differed from LongList before
the new ticket in 5/32 Cross cases. The same-state control avoids
that confound and all its edited answers matched LocalPrice.

This was not a large cumulative gain over the local restriction.
Cross expected income +1.21 [1.08,1.34] per 100 vs Pocket, but
only **+0.029 [0.020,0.038]** vs LocalPrice. The latter catches
up once it gets examples. And **fail on Local**: −0.030 per 100
vs LocalPrice, with neither version able to keep using a local
amendment in the last 64. A restriction on applying a fitted change
is weaker than estimating two local effects. This is prediction
within a supplied interaction family, not discovery of an arbitrary
law. The next scientific question is whether the new information
can keep or retire the extrapolation itself.

## P108 · check memory before adopting the faster estimator

[Fit memory](fitmemory.py). At 9 inputs, recheck two complete
P100 Pocket lives (Short 0 Add, Long 3 Cross) by their ordered
[public digests](results/invite-digests.json). Reverse order
of implementations. Require every raw life hash and every ordered
physical table to agree; report single-process CPU time including
evaluator, probes and initial fits. Also compare cold and warm
peak allocations of one complete isolated fit on generated
1,024-row frames at d=3,9,13,16. Check that NumPy allocations are
observed. Traced Python allocations are not process RSS, all
native scratch space, a worst case or a production limit.
Keep the acceleration optional regardless of outcome. Consider
an explicit opt-in for a later standalone research interface
only if this completes, the 9-input mean fit improves ≥1.5× on
each life and the 16-input peak remains below 32 MiB on the
sample. No behavioral improvement can be attributed to it.
Cap 240 s.

### P108 · offer the fast path explicitly, not by default · 02:55 UTC

[Fit memory](results/fitmemory.json), a239220, 12.05 s elapsed /
12.04 child CPU. Both complete lives and all 64 physical fits
matched. Mean fit CPU (ms) 11.88 → 3.07 on Short 0, 11.75 → 3.09
on Long 3. Whole evaluation (seconds) 1.150 → .830 and 1.099 → .809.
With the cache cold, peak traced allocations in a full synthetic
fit (bytes) rose from 201,808 to 1,674,201 at d=9; from 236,316
to 7,313,513 at d=13; and from 262,088 to 17,083,983 at d=16.
The last peak is 16.29 MiB, within the sample ceiling but 65×
the original. No silent change. On a memory-constrained machine
keep the ordinary implementation. This is a fixed-size search,
not a scaling solution.

Before this checkpoint a prepared update declined to overwrite
an existing older diagnostic called footprint. No branch or job
change occurred. Renamed the *new* file fitmemory and resumed
from the already verified study receipts.

P106–P107. Verified private evidence: `graph-agent-transfer-evidence-44.zip`
(993,198 bytes), SHA-256
`79f54fbda0269e8e3b6353af062cab3ada97d4f85f28d0679a8b74c559d57ffc`.
See [recovery](../docs/RECOVERY.md).

## P109 · one import path without inheriting a laboratory

[Worker](WORKER.md) exposes the selected research prototype without
a switch for individual tasks. The LongList module previously pulled
in 22 transfer modules (including itself, counting static imports)
and a production dependency through unrelated predecessors.
Move the *same* physical functions, quotation record, projection and
shared menu evaluator to their runtime owners. Keep old names as
imports. No new graph initialization, feature pruning or changes to
the issued command rule. Before publication, in a private copy:
285 transfer tests passed (76.16 s); the seven standard Worker
modules total 855 lines including comments and study relatives.
Neither production code nor the evaluator loads on first import.
Recheck the focused tests in this checkout.

[Exhibit](exhibit.py) must verify every paid and edited receipt
listed in the worker guide, four workers, cap 480 s. Include both
input styles through the actual histories and their probes, the
optional builder on the fixed subset and a prior life outside this
family. Check the words and payouts through their canonical
digests, not average metrics. Only after equivalence is verified
consider the separate problem of learning which extrapolations to
retire. No production changes or global usefulness claim.

### P109 · a compact worker with an exact public replay · 02:58 UTC

[Verification](results/exhibit.json) on 889b4a0. **All 125
checks matched**, including all 96 P107 LongList trajectories, 24
additional batched recomputations, both Pocket and Retarget pairs
and the old P37 case. 659,742 reconstructed paid decisions (some
deliberate repeats), 60.78 s elapsed / 240.96 child CPU. The
latest guide and two-life witness: [Worker](WORKER.md). Not a
claim of exact equivalence on arbitrary new inputs.

On Short 0 Same, first new relationship at command **3,976**.
For Cross and Local the two active price definitions had zero
immediate bids. Forecast +.089528, action 1 probability 7/8;
it chose 1 in both. At delay 3, sensor 0 has price −.198951
when sensor 6 is off, but +.198951 when sensor 4 is also off.
All 16 new edits passed on Cross and none on Local. Withhold
the extrapolation and these counts exchange. A current control
does not tell this worker when the extrapolation is no longer
legitimate. The old production controller was not replaced.

## P110 · can it learn when its extrapolation stops working?

LongList has a structural defect on Local: even perfect parameter
estimates cannot generally retain both old and new correct prices.
[Scope](relative.py) may now price the two directions of a relative
sign differently. Ordinary candidate discovery, eight menu choices,
issue-time learning and physical model unchanged. Compare a common
sign transformation (no correction free, otherwise log 4) to a
pair of different ones (log 16). For a missing argument, use the
correction only where both alternatives agree. PerCase permits
exactly the same 16 hypotheses but pays a separate log 4 for each
nontrivial transformation, so a never-observed relation has no
automatic license. Both see only the learner's own signs and bills.

This is deliberately tailored to a known hole. Do not call it
a newly invented interaction. Reuse all P107 cases. Reproduce
LongList and LocalPrice; compare the two new rules. Require:

* Local late ≥65% on the last 64 and last 32 of **each** relation,
  ≥10 pp over LongList late. Report both training directions.
* For Add and Cross keep ≥65% in each of the old/new first edit
  cells, fresh and held new halves and late 64, ≤5 pp loss to
  LongList on first old and new, single controls, pre-training,
  cash and late 64. First new Cross ≥10 pp over PerCase and the
  same-state no-extrapolation control.
* Report whole-life income and cost. Do not call a positive
  early transfer a whole-life advantage over a cheap local rival.
  The opposite first result on Local remains mathematically tied
  to the first result on Cross.

If successful, challenge the scope on a *different* source of
locality. If not, inspect the true reason rather than adjusting
the fee. Scope checked, cap 1,200 s.

### P110 · scope can shrink, but in a supplied language · 03:02 UTC

[Scope](results/scope.json) at f0e2a3f. 384 open lives, 2,015,232
paid steps, 24 repeats, 136.34 s elapsed / 779.69 child CPU.
All 192 P107 overlaps reproduced. [Scores](results/scope-matched.json).

| % | New Cross edits | Late Add | Late Cross | Late Local | Old / new Local tail |
|---|---:|---:|---:|---:|---:|
| LongList | 84.38 | 88.77 | 85.40 | 49.76 | 57.23 / 43.16 |
| PerCase | 15.62 | 87.70 | 71.92 | 85.25 | 83.20 / 87.60 |
| Scope | 84.38 | 88.33 | 85.21 | 80.62 | 77.54 / 83.20 |

Scope retained P107 first edits, including both halves. Against both
local controls +68.75 [45.85,91.65] pp on new Cross. **Pass for
this targeted correction**. On Local training same vs opposed,
late 79.79% vs 81.45%; over LongList +30.86 [26.57,35.15] pp,
expected pay +0.141 [0.114,0.167] per 100, cash −0.68 pp.
First new Local still just 15.62%; PerCase actually out-earned
Scope there by .059 [ .040, .079] per 100. Sharing a correction
paid off on Cross (+.116 [ .087,.144] vs PerCase), not always.
Approximate worker time .221 vs .211 ms/step LongList.

**Important alternative**: with two nonzero signed readings s,t,
choosing whether to reverse s by their relative sign s*t can
amount to using t or −t instead! Indeed s*(s*t)=t. Success is
not evidence for a general classification of conditions. This
makes switching the argument a particularly strong simpler rival.
