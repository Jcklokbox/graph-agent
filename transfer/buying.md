# Is every additional opportunity worth opening?

## P100 · is another paying opportunity always worth opening?

A different test of relevance. Yesterday's treatment of unknown
future inputs is inappropriate if an old observation **will**
determine the price of a future opportunity. The next command
can read current memory. Can this change the decision **now**,
on the first occasion two previously separate skills are needed
together?

[Invitation](invite.py). Nine anonymous signs and one scalar
bill. Write r for an opportunity to buy, p for the instruction
that opens its gate, b for arrival of the other service. A signed
command a at time j makes g' = r [a=p]. The other gate h'=b. A
visible advance signal k becomes the next reading s'=k. A marker
D writes z into t for the next time, else t is the reading of z
at its most recent **previous** mark. Orientations are random,
not labels. An ordinary command issues 24 a g s and 26 a h t to
different settlement delays 3 and 11 (also exchanged), summed
with 50 into a single Bernoulli payment. The model sees neither
these variables nor a score for declined actions.

Until an unannounced cut near 3,072, r and b have never been on
together. Now, at an empty opportunity, both are on. The next
frame cannot open a further gate. In Add the two price terms
continue; in Cross only the 24-term reverses on joint service.
No observation can distinguish these laws at this first decision.
For the additive continuation, opening while k=t' raises the next
best payoff from 76 to 100, but **drops it to 52 if they differ**.
The winning command next time is always t'. Therefore today's
action should invert when the relevant marked sign in that
comparison changes. In Cross the two opening decisions are
complementary, not both learnable before the first shared bill.

[Prospect](prospect.py) differs from Retarget only in which
inputs are treated as known when valuing the alternatives one
frame ahead. It uses actual current memory at that time for
every ordinary price term. Later forecasts deliberately ignore
future memories, as before. Snapshot instead substitutes today's
latest value; Pocket retains the same new forecast without
local accounts, notices or reactivated questions. Teller has
no physical look-ahead. No actor receives the evaluator.

At the cut require exact paired histories until the first differing
paid bill. Score 32 edits: both directions of p and k, old and new
z, and both marker values. For the old z edit **only** its coordinate
in the previously stored frame, not learned coefficients or cash.
All other changes are to the actual anonymous current observation
(both learn and step). Same action coin, no feedback to the real life.
The unedited fork must match the real choice. Eight b=0 controls,
without the other service, should favor opening for either k.
Evaluate 16 open schedules, counting the mean and the **entire**
paired set, not 512 independent trials.

On Add require ≥70% in the first disputed table, ≥65% in each half
(new mark / stored), all 32 correct on ≥6 of 16 schedules, and ≥70%
in the single-service control. Require ≥15 pp over Retarget on the
full table, ≥10 pp over Snapshot on held memory, ≤5 pp loss vs
Retarget on trained pre-cut prices and actual following cash choices.
Report first real purchase, late 64, expected payment and conditional
cost on both laws. Prefer Pocket if within 3 pp on both halves and
the controls. Do not credit the Cross challenge on first transfer;
require ≥65% on the late 64 in each law to claim adaptation. If a
narrow result is promising, try a cheaper rival or first failure
analysis before expanding the claim. Invite checked, cap 1,200 s.

### P100 · the first purchase used its future memory · 02:28 UTC

[Invitation](results/invite.json) at 7ef15a4. 160 lives, 655,360
paid choices and 20 repeats. 50.06 s wall / 278.16 child CPU.
80 law pairs matched through 249,365 commands, including all
3,200 paired edited choices. [Calendar scores](results/invite-matched.json).

| Add % | First actual | 32 edits | All 32⁽¹⁾ | Fresh | Held | Only | Late Add | Late Cross |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Retarget | 43.75 | 50.00 | 0 | 50.00 | 50.00 | 90.62 | 50.59 | 49.51 |
| Snapshot | 50.00 | 67.19 | 0 | 84.38 | 50.00 | 87.50 | 55.47 | 48.83 |
| Prospect | 75.00 | 84.38 | 11 | 84.38 | 84.38 | 87.50 | 71.19 | 48.73 |
| Pocket | 81.25 | 87.50 | 12 | 87.50 | 87.50 | 87.50 | 79.10 | 49.22 |
| Teller | 31.25 | 50.00 | 0 | 50.00 | 50.00 | 50.00 | 50.29 | 50.29 |

¹ Number of complete schedules out of **16**, not a percentage.
**Pass on Add, select Pocket for this question**. Prospect +34.38
[22.10,46.65] pp over Retarget on the edited table; the same
over Snapshot on held memory. No loss on trained Add or subsequent
cash commands. Expected total gain over Retarget only +0.19
[0.12,0.26] per 100: most decisions are elsewhere. Pocket:
+0.74 [0.51,0.97], 0.207 vs 0.364 ms/step and no need for
the three additional price mechanisms. It still learns physical
dependencies, keeps event-indexed observations and values
future alternatives. Not a memoryless action table.

**Fail on adaptation.** Pocket made just 12.50% of initial Cross
edits correctly and only 49.22% in the last 64 actual purchases,
even though 84.90% of the following cash choices were right.
The same sum that was productive **before** the first receipt
was a bad extrapolation under an incompatible law. Losing on
the first question there is inevitable conditional on winning
it here; failing to learn afterward is not. Next scientific
question: can two separately nominated terms learn a joint
exception without sacrificing the additive case? First check
the exact cost-improvement candidate already prepared.

P99. Verified private evidence: `graph-agent-transfer-evidence-41.zip`
(668,507 bytes), SHA-256
`40b526af5041ed8934eab1c7553a262210851e732202b2f07f9a21cdaa996928`.
See [recovery](../docs/RECOVERY.md).

## P101 · can the refit spike be reduced without changing a single table?

[Roller](roller.py) groups bitsets for an entire address size.
Count candidate support and exceptions in batches with NumPy 2.
No language-level loop over failing destination rows. For the
survivors preserve literal order, screening cost, scalar additions
and the old strict tie rule. A full-width exact score cannot be
beaten. Fall back for other widths or missing bit-count support.
This is an experiment, **not** the default estimator.

[Paired timing](clockcost.py): two previously registered P91 lives, Short 0
Flat Carry and Long 3 Noise Trick, Retarget. Reverse the order
of the implementations between lives. Match all choices,
payments, probes and scores to the public digests and the two
ordered sequences of physical tables to each other. Report serial
CPU for commands and for fits separately. Fit timers cover every
called fit, including probes and final payment; command timers
cover actual choices only, including the preceding real learning
call and the small cost of hashing fitted tables. Single process,
one sample per cell. Require ≥1.8× faster mean fit and ≥1.4×
faster mean action on both. Measure temporary memory and try a
different width before preferring a faster version. Cap 180 s.

Separate transport check: [single live fetch](../ops/TRIAL.md#one-live-fetch-instead-of-two-live-reads). Keep the independent upstream read; remove a redundant second one only for a confirmed connector child. No change to the ordinary launch gate.

### P101 · exact on two open lives, faster in bursts · 02:32 UTC

[Clock](results/clockcost.json) at e9a5bf1, 26.34 s elapsed /
26.28 s child CPU, NumPy 2.4.6. Same full receipts for both
implementations, 16,384 paid decisions apiece, all 128 ordered
physical maps identical. Each cell below is CPU ms for one call.

| P91 case | Mean fit old → batched | Mean command | Peak command |
|---|---:|---:|---:|
| Short 0 | 60.19 → 12.40 | .880 → .508 | 93.14 → 42.36 |
| Long 3 | 60.34 → 12.26 | .973 → .601 | 111.23 → 46.31 |

Passed on these two cases only. Fit 4.85× / 4.92×; command 1.73× /
1.62×. Medians nearly unchanged or worse: .171 → .172 and
.186 → .190. This addresses a spike, not per-tick overhead.
Test a different width and memory cost before using it elsewhere;
do not rewrite old runs. The first live direct-child handoff
also succeeded: 9.09 s between entering the fresh-fetch command
and receiving the checked revision. This is not the full cost
of publication or a controlled estimate of savings.

P100. Verified private evidence: `graph-agent-transfer-evidence-42.zip`
(343,312 bytes), SHA-256
`ad6a32ad74827ffc4236254de96272201352c07006eb1c1854da2fa77e68f8f5`.
See [recovery](../docs/RECOVERY.md).

## P102 · can the worker repair a bad joint projection?

[Meet](meeting.py) adds a bounded exception to Pocket. When two
nominated terms both apply, book the signed evidence for each at
its own estimated delay. Only use ordered terms with distinct
present gates. A large opposite score changes the term's sign
**in the joint case**, both in today's price and in a projection.
Use up to eight ordered addresses with 128 payments each. The
address names the first term and the other activation condition,
not the other price. That pooling can be wrong. No settlement tags.
This is a specific bias toward two-term sign interactions, not a
newly discovered general language for nonlinear reward. No changes
to the earlier nomination step, so an exception may disappear
together with its original terms.

On the same 16 already seen P100 schedules retain first behavior
(≤5 pp lost on first Add table, halves, single and trained). Require
≥65% late in each law, ≥10 pp gain vs Pocket late Cross, ≤5 pp
loss late Add and on subsequent cash commands. Confirm a planning
contribution only for ≥10 pp over CashOnly (exception for current
cash but not projection). Test DirectMeet with ordinary chosen
action instead of the innovation, no preference for complexity
without evidence. Report paired uncertainty, reuse full additive
and incompatible laws, no selected calendars. Observe whether
Pocket repeats. For failure diagnose nomination vs application;
do not change the threshold after observing outcomes.
Meeting checked, cap 1,200 s.

### P102 · a local price correction fails to repair decisions · 02:36 UTC

[Meeting](results/meeting.json) at 9d21542, 128 open lives,
524,288 paid commands and 16 full repeats; 34.09 s elapsed,
184.77 child CPU. [Paired data](results/meeting-matched.json).
All 32 overlapping Pocket receipts matched P100. No competitor
changed a single prefix through the first joint decision or any
of its 40 edited choices. The innovation did not help here.

| % correct | Late Add | Late Cross | Next cash Cross |
|---|---:|---:|---:|
| Pocket | 79.10 | 49.22 | 84.90 |
| Meet | 79.10 | 50.20 | 84.90 |
| CashOnly | 79.10 | 49.12 | 84.86 |
| DirectMeet | 79.10 | 51.95 | 84.90 |

**Reject**. Cross late Meet − Pocket +0.98 [−0.76,2.72] pp,
Meet − CashOnly +1.07 [−0.67,2.82], ordinary DirectMeet − Pocket
+2.73 [−0.99,6.46]. No gain at the required size. Opposite
evidence might have arrived only after one of the two terms
disappeared. Distinguish these before building another learner.

## P103 · is the forecast still able to use that exception?

[Readout](episode.py) on every P102 Meet and Pocket life.
Hold the observed trajectory, random coin and the actual current
physical model and memory fixed. Recreate complete receipts;
any difference invalidates the diagnostic. On the last 64 invitations
compare independent one-off menu interventions: use the current
terms or nominate those that were active at the very first ticket;
project their sum or flip one term only on coactivation. Count
whether the two correct delay/column/gate addresses are structurally
present (price signs not required); track live Meet flags.
The intervention does **not** alter the immediate bid. If using
the incompatible projection on the current menu cannot rescue
≥65% late on Cross but repeating the first menu with it can, work
on retaining useful questions while isolating their conflicting
answers. If the current menu suffices, investigate the estimator
of the correction itself. This uses the test boundary and laws,
so it may direct research but cannot earn a capability.
Cap 240 s, four workers.

### P103 · the correction lost its address · 02:38 UTC

[Fixed-history intervention](results/episode.json) at dd31d17.
All 64 P102 receipts reproduced. 19.47 s elapsed, 76.11 child CPU.
At first, both structural addresses were present in 14/16 schedules.
Per 1,024 late decisions (16 calendars), both were still present
in 813 on Add. On Cross:

| Worker | First term | Second | Live flag | Actual correct | Flip now | First menu + flip |
|---|---:|---:|---:|---:|---:|---:|
| Pocket | 40 | 1024 | 0 | 504 | 550 | 847 |
| Meet | 21 | 1024 | 20 | 514 | 540 | 847 |

Giving Meet the opposing joint projection only raises this to
52.73%. Returning the **initial menu and the opposing projection**
raises it to 82.71%. Returning the first menu alone leaves only
184/1,024 right on Cross. Thus a correction is worth learning but
its own discovery can erase one of its premises. This is not a
proof of why each term was lost or that identifying the first
menu without the test boundary will work.

## P104 · let the value of keeping a question depend on its split answers

[Joint](joint.py). Compare only the ordinary nominee and one
previously selected two-part menu on the same recent chosen
exposures, not old payoffs. Pay the same fee per fitted column.
The alternatives are a linear sum and the same fit plus, for
each contributor, a correction when the other gate also applied
**at issue**, not at its settlement date. Fit magnitudes, not an
assumed inversion. The score is twice the ridge reduction of
squared error minus half log(n) per coefficient. It is a bias
toward small models, not a calibrated hypothesis test. This
uses actual purchases and is vulnerable to biased selection.
No supplied law, sign, identity of a cut or role of a port.

JointFresh cannot retain a menu. JointLinear may retain it but
cannot split. Repeat Pocket and DirectMeet as receipt controls.
Same already spent P100 schedules and P102 late, cash, initial
and trained thresholds. Require ≥10 pp late Cross over each
ablation to call both operations necessary on this contrast.
If a cheaper competitor fits, prefer it. If it works, test one
new combination rather than simply repeating the same joint
cases. An independent criticism applies: forecasting the sum
of two estimated contributions does not show that the worker
has learned a law that transfers between joint conditions.
Jointprice checked, cap 1,200 s.

### P104 · both changes helped; the declared target still failed · 02:41 UTC

[Jointprice](results/jointprice.json), source 0aa528d,
160 lives and 655,360 paid ticks, 20 repeat lives. 39.97 s
elapsed, 219.12 child CPU. All 64 overlapping P102 receipts
matched. [Calendar means](results/jointprice-matched.json).

| % | Initial Add edits | Late Add | Late Cross | Cash Cross |
|---|---:|---:|---:|---:|
| Pocket | 87.50 | 79.10 | 49.22 | 84.90 |
| Keep a menu only | 93.75 | 86.52 | 37.11 | 85.47 |
| Split prices only | 87.50 | 79.10 | 51.56 | 84.72 |
| Joint | 93.75 | 86.52 | **63.96** | 85.24 |

Joint late Cross +14.75 [5.91,23.58] pp over Pocket, +26.86
[11.00,42.71] over JointLinear and +12.40 [3.08,21.73] over
JointFresh. Expected income increased 0.57 [0.41,0.73] per
100 over Pocket. Both operations earned their place here, but
63.96 is not 65. Only seven schedules reached 65 on their own.
Do not clear the adaptation criterion. Inspect the failures.

## P105 · which part failed at the end?

[Audit](lapse.py) all 32 Joint lives against the P104 receipts.
On each last-64 invitation classify: wrong or absent structural
address, unsplit pair, split with the first but not the second
sign reversed, or another split. Report actual paid choices.
If the larger group of all Cross errors arises on absent addresses,
check *which* term was lost before changing thresholds. If the
pair survives but remains unsplit, check a different restriction
on the interaction fit. Do not tune to 65. Diagnostic only,
no data fed back, cap 240 s.

### P105 · prices remained fragile · 02:44 UTC

[Audit](results/lapse.json) at e0c69ae: 32 receipts matched,
9.69 s elapsed / 37.32 child CPU. On Cross the second address
survived on 1,024/1,024, the first on only **430**. In its absence
287/594 right, with it but pooled 1/9, with first but not second
reversed 367/421. Thus 307 of the 369 errors came with no first
address and just 8 with both addresses but no split. On Add
997/1,024 retained both; none had a split on these addresses.
A broader archive is a better immediate bet than relaxing an
arbitrary threshold. Reducing the statistical cost of diagnosing
a sign change could still prevent *early* address loss.

P102–P105. Verified private evidence: `graph-agent-transfer-evidence-43.zip`
(622,115 bytes), SHA-256
`d52d11896aa29aec2e12b7ccf6775ddf0d739d72162d01dd43b607ff7bb08745`.
See [recovery](../docs/RECOVERY.md).
