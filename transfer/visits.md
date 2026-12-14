# Choices that change later opportunities

[Current record](README.md) · All examples are open.

## P17 · can a choice become worth making before its own price improves?

Addresses carry not only evidence: **buying one action can change
another's future value**. In the old resource panel the latest
command mattered but exploiting that relation could hurt once it
vanished. See [the exposed old panel](prior.md). Here both the onset
of a dependence and its removal can be **invisible to the previously
optimal behavior**.

[Orchard](orchard.py). Between visits to a target word, 0–4 other
paid actions occur on five possible distractor words (repeats allowed).
At the target, arbitrary commands H (harvest) and C (rest) have
these prices, in cents per visit. A third action, where present,
pays 10. The price after rest depends on the **previous command at
this word**, not the previous physical step. The learner gets no
hint about the target, countdown, map or names.

| Open pair | Before and unchanged twin | After in changed twin | Best long-run behavior |
|---|---|---|---|
| Onset | H 45, C 25 | H 95 **only if** preceded by C, else 45; C 25 | repeat H → alternate C,H |
| Release | H 95 after C, else 45; C 25 | H always 95; C 25 | alternate → repeat H |
| Lure | H 63, C 12 | H 93 after C, else 63; C 12 | keep H, despite real influence |

There is no warning to a habitual harvester at onset or a perfect
alternator on release. On the lure the apparent 30-cent effect
is **not** worth its cost. 160–200 visits, cut at 40–60%, graded,
one-coin, and three-action three-coin regions × eight fresh calendars.
Twins share all readings, draws and commands up to the first *actual*
different bill. Score an informative transition and an actual different
bill separately; right-censor both at the full number of remaining
visits. Require exact pair-prefix checks. We score the selected action,
not an unrealized alternative. Filler words pay 80 for a fixed
favorite and 30 otherwise.

[Notebooks](sequence.py): independent local pages use the preceding
command and renewing bill estimates. Flat uses pooled immediate prices;
Here estimates immediate rewards conditional on that command. There
looks one extra visit ahead, Path eleven, applying a factor .9 per
visit; only the first command is bought. These four get the same
exogenous 10% invitations and tie stream, even on intervening choices.
Options competes using **two-command programs**, both paid at that
address, with real startup and unfinished choices charged. Keep
Context and MutualFresh. Comparing forecasts isolates planning depth
only in the fixed-invitation set; report all incomes and timing.

- Main comparison: **after-cut expected income per 100 target visits**
  in each of the six cells; per-calendar, equal area weight, descriptive
  stratified ±2SE. Check the finite-horizon upper bound separately
  in each phase from the actual entry state. The scorer knows the
  horizon and prices, not future noise. Bellman action losses must
  telescope to the oracle gap. Report last-16 pre and post gaps ≤5
  (including the very last decision) jointly, probes, interleaved
  and realized income separately.
- Prediction: There improves on Flat by ≥5 on changed onset and by ≥3
  on persistent alternation (unchanged release); losses ≤2 elsewhere.
  Require no worse than −2 against the strongest *one* other policy by
  equal-six-cell expected income in any cell, and ≤1 point loss to
  Flat on background. Report the most damaging individual counterexample
  too. If a simple macro or immediate rule is within 2 throughout, prefer
  it. If a guard fails, distinguish never getting a signal from failure
  to act on it. Do not tune invitation rates here.
- `transfer.study orchard checked`, cap 1,200 s; standard mandatory
  rotation. New open exercise only; not a product candidate.

### P17 decision · 19:31 UTC

**Do not accept There. It misses the release guard.** [Results](results/orchard.json),
[cost](results/orchard-cost.json), revision
`310017689e1150075a22d48a2700ef2d3c0c67f3`.
1,008 lives, 535,724 paid choices, 42 repeated (20,860 steps), 13.90 s
wall and 77.17 child CPU. 504 prefix pairs, 495 actually different
bills. All nine non-distinctions were on lure. No claim of a silent
trigger on these censored lives.

| After-cut cents per target visit | Onset same / new | Release same / new | Lure same / new | Mean | Both phases within 5, % | Background | All paid | ms/tick |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Context | 40.70 / 47.56 | 56.13 / 91.13 | 59.64 / 60.95 | 59.35 | 54.86 | **77.58** | **70.17** | .772 |
| MutualFresh | 40.47 / 46.83 | 46.48 / 94.21 | 60.04 / 61.59 | 58.27 | 29.17 | 75.73 | 68.21 | .064 |
| Flat | 42.09 / 45.94 | 46.21 / 90.97 | 60.07 / 61.36 | 57.77 | 33.33 | 76.12 | 68.73 | .012 |
| Here | 42.90 / 46.41 | 46.73 / 90.76 | 59.97 / 61.36 | 58.02 | 34.03 | 75.90 | 68.60 | .013 |
| There | 41.41 / 51.14 | 56.14 / 88.64 | 59.96 / 60.91 | 59.70 | 57.64 | 75.27 | 68.81 | .015 |
| Path | 40.98 / 51.21 | 56.04 / 88.75 | 59.93 / 61.10 | 59.67 | 56.94 | 75.30 | 68.87 | .026 |
| Options | 36.51 / 50.97 | 52.19 / 90.33 | 55.49 / 57.96 | 57.24 | 22.22 | 74.18 | 67.11 | .006 |

First three columns and background are **expected**. “Both” checks
the final 16 target visits of each phase against its own finite-horizon
optimum. “All paid” is realized, including all pre-cut and unrelated
visits. 24 paired area/calendars per task. Path was the strongest fixed
target competitor by the chosen rule; its cell means were within 0.44
of There. No reason here to buy the longer forecast. But neither beat
Context on total paid work.

There vs Flat: changed onset +5.20 [3.51,6.88], persistent alternation
+9.93 [9.24,10.62], **release −2.33** [−3.46,−1.21] vs a floor of −2.
Other three cells −0.67, −0.11, −0.45; worst background −0.94.
The interval spans the allowed loss but the point rule failed. On the
worst release example vs Flat (coin, 3), −11.44: There waited 37 target
opportunities for the first different bill, Flat zero.

[Partition](losses.py) the post-cut DP cost / 100 target visits at
the first *actually* different bill (including its choice in “before”).
On release There: 2.49 before, 3.88 later; Flat 0.07 and 3.96. The
shortfall was in **eliciting evidence**, not additional average loss
after it. Of There's later cost, 3.78 was on invitation steps. This does
not estimate the value of turning exploration off. Onset tells the
opposite story: 1.53 before, 7.37 later for There, vs 1.34 and 12.73
Flat. Here a better first test alone cannot close the remaining gap.
There reached both phase targets on only 8/24 changed onset lives.

Mean visits before the first informative transition / changed bill
for There: onset 8.67 / 9.96, release 4.92 / 6.96, lure 22.50 / 32.25.
Corresponding Flat: 6.62 / 8.79, 0.25 / 0.42, 23.96 / 35.58.
Charging uncertainty should depend on what the learner's **own policy**
cannot reveal. First check the stronger passive-copy alternative raised
in Review B; a learned transition need not prove causal attribution.

## P18 · does my rest restore the resource, or is it just the calendar?

Follow-up to **Review B**. A completely passive clock can reproduce
the whole history of an opportunity that actually depends on a choice.
An ordinary replay is incapable of telling which world paid the bill.
[Intervention](yoke.py) on P17's **exposed** unchanged release calendars,
using Flat, Here, There, Path, all with the same actuator interface.

- One reference life per calendar and method. The live site always
  rewards H more if the subject bought C on its preceding visit.
  The passive copy has a fixed availability schedule indexed by visit:
  H pays more if the **reference** bought C on its preceding visit.
  The copy never sees or influences the reference. The schedule is
  therefore policy-specific. Use only within-method contrasts for
  comparing money; not a common passive world for ranking policies.
- Recompute both unperturbed lives. Demand identical actions and bills
  for their entire duration and exact matching of the live reference
  to P17. In the remaining four lives run both legal interventions on
  both worlds. At the midpoint cut (plus one if needed for an even
  remaining horizon), replace the proposed command **before purchase**
  at two visits with C,H or H,H. Charge both, remember the command
  actually used, keep the original proposals too. All input, coins
  and own choices must agree up to the first actual different bill
  between live and passive under the same intervention.
- On the second forced visit, the **expected** H-price contrast between
  interventions is +50 cents live and zero passive. Actual payments
  can still coincide. Both branches matter: if the reference rested
  on the first pulse visit, H,H is diagnostic; otherwise C,H is.
  The other pulse is a control for the second bill, **not** guaranteed
  to reproduce the entire future. Never require matching histories
  downstream of a change. The grader sees these labels, not the actor.
- First free return after the diagnostic pulse: only C is optimal
  live (even horizon, previous H), only H on the passive copy.
  Require both answers right on ≥25% of all 24 matched units;
  report the ceiling given an actual different bill. Late: both
  final 16 mean regrets ≤5 cents on ≥50% of units and live mean
  regret ≤6 cents per free visit. Compare passive regret before
  and after the pulse on matching suffixes. Keep **all** experiments
  including coincidences, cost including both forced commands, and
  report models separately. Forecast: There can alternate but fails
  at least one of the separation tests. Correct answers do not prove
  a causal model; a bad result rules out those specific behaviors.
- If this fails, first locate the opportunity to get information.
  Do not train on the diagnostic label. `transfer.study yoke checked`,
  cap 600 s, 96 sets × 6 lives, standard repetition rotation.

### P18 decision · 19:35 UTC

**No method passed.** [Results](results/yoke.json), [cost](results/yoke-cost.json),
revision `e89c6de3a58eecbfac47009fc44dd584fbe99ea2`. 96 sets,
576 lives, 310,200 decisions; 12 whole sets replayed (36,288 steps);
1.47 wall seconds, 6.85 child CPU. Every original live action and
payment matched P17. **96/96** complete unperturbed passive copies
reproduced the same actions and bills as live. Yet in every set
changing just the first forced command moved the expected second
bill by 50 cents live and **zero** on the copy. Average realized
contrast +50 vs zero; diagnostic bills actually differed on 19/24
per method. Thus 19/24 is the ceiling for first paired separation,
not the number of opportunities where separation was learnable.

| Notebook | First both / 24 | Late both / 24 | Live gap | Passive gap before → after | Total pulse cost live / passive |
|---|---:|---:|---:|---:|---:|
| Flat | 0 | 0 | 13.93 | 2.32 → 2.50 | −16 / +33 |
| Here | 1 | 0 | 13.30 | 1.95 → 1.91 | −20 / +17 |
| There | 5 | 12 | 4.19 | 10.08 → 7.39 | +34 / −239 |
| Path | 5 | 13 | 3.99 | 9.98 → 6.49 | +4 / −308 |

Gaps are expected cents lost per target visit on the common free
suffix, pulse cost is expected cents per **whole** run from intervention
(including forced commands) vs the unperturbed life. Negative means
a gain. Each passive schedule is specific to its row. There reduced
passive gap by 2.69 [1.05,4.33] cents after intervention; Path by
3.49 [1.75,5.23]. This does not say the agent understood the cause.

There and Path each got both first actions right on 5/8 exact-meter
sets but **0/16** noisy sets, missing the 6/24 target. All five
successes followed C,H. This directional exposure depends on each
policy's reference, not a randomized assignment of diagnostic pulse.
A different paid bill does not necessarily imply a detectable switch.
Here fails later even with a good passive answer because it does not
plan a sacrifice. This check was worth doing after the independent
reader's suggestion; no evidence of broad attribution.

Next distinguish paying to refresh a stale single choice from paying
to reach a stale **transition**, including one that the agent's current
habit cannot expose. Test onset and release separately and include
stationary opportunity costs. Do not train on intervention labels.

## P19 · should we pay for reaching an experiment?

P17 and P18 data: owner Library `graph-agent-transfer-evidence-07.zip`
(983583 bytes, SHA-256 `ebf07f9859480ba57779bab32672dc20c4be603aa6bf930dd23081d05a80e0d2`).
[Plan and verdict](visits.md). New direction opened 19:37 UTC. Test
the smallest new choice on **exposed** P17; no label or evaluation
time in the policy. Only bills received, previous command and age
per observed word. No discount, lapse or invitation rate search.

[Offer](investigate.py) the usual .04√age, capped at the remaining
headroom, to one bill. Keep the two-visit forecast, forgetting,
smoothing and tie stream of There. Age in visits to the site since
a command (**ArmAge**) or particular transition (**EdgeAge**) was
last bought. **LoopAge** gives a repeated transition the same optimistic
revision on both purchases. **ReachAge** asks whether it would pay to
obtain an opportunity to test a *different* edge next time. Only one
price can be revised. No obligation to follow through next time;
buy and pay one step now. No exogenous invitations in these four.
These are competing rules, not equal amounts of exploration. Charge
all resulting mistakes on target and unrelated words.

- Prediction: ReachAge earns at least 1 cent per post-cut target
  visit over There and 0.5 over **each** of ArmAge, EdgeAge and
  LoopAge on the six-cell mean. Against There require no cell below
  −1.5, no more than 1 loss on aggregate background or total expected
  income. Against Flat require ≥+4 on changed onset and ≥−1.5 on
  release. Include Flat and There again and verify their P17 tapes;
  report P17 Context separately. Use the same calendar aggregation,
  censoring and descriptive intervals. No promotion on this screen.
- If vetoed, inspect decisions outside the nominal and LoopAge
  maximizing sets on ReachAge's **own histories** and the regret
  through the first different bill vs later. Timing of costs does
  not identify a causal contribution. Do not retune the age factor.
  If a simpler policy accounts for the result, stop here and study
  unknown external rhythms instead. If useful, freeze for fresh
  onset, release and external rhythms. `transfer.study age checked`,
  cap 600 s. Standard rotation; `transfer.losses ROOT --age` also
  verifies actual offer choices outside the timed estimation.

### P19 decision · 19:40 UTC

**Reject the reach bonus; keep the cheaper command-age alternative.**
[Results](results/age.json), [cost](results/age-cost.json), revision
`e1dc7dd9346c3d88f90032918ce4e29191ed6163`. 864 lives, 459,192
steps, 36 repeats (17,880 steps), 2.87 s wall / 13.53 CPU. 407/432
twins eventually had a different paid bill. Flat and There reproduced
all 288 P17 histories (153,064 steps). [Offer replay](losses.py) of
all four alternatives also matched (6.25 CPU seconds extra).

| Cents per target visit | Onset same / new | Release same / new | Lure same / new | Mean | Background | Earned overall |
|---|---:|---:|---:|---:|---:|---:|
| P17 Context | 40.70 / 47.56 | 56.13 / 91.13 | 59.64 / 60.95 | 59.35 | 77.58 | 70.17 |
| Flat | 42.09 / 45.94 | 46.21 / 90.97 | 60.07 / 61.36 | 57.77 | 76.12 | 68.73 |
| There | 41.41 / 51.14 | 56.14 / 88.64 | 59.96 / 60.91 | 59.70 | 75.27 | 68.81 |
| ArmAge | 41.12 / 53.40 | 57.64 / 92.38 | 60.23 / 61.11 | **60.98** | 77.07 | 70.28 |
| EdgeAge | 41.66 / 53.17 | 56.11 / 92.68 | 60.35 / 61.14 | 60.85 | 77.35 | 70.46 |
| LoopAge | 40.81 / 51.76 | 54.87 / 93.33 | 60.04 / 60.75 | 60.26 | 77.52 | 70.52 |
| ReachAge | 42.14 / 50.90 | 54.74 / 93.19 | 61.43 / 61.88 | 60.71 | 77.62 | **70.58** |

ReachAge improves 1.01 [0.39,1.63] over There but **−0.27**
[−0.80,0.26] vs ArmAge, −0.14 vs EdgeAge, +0.45 vs LoopAge. Its
overall expected 70.39 beats There 68.55; the best overall realized
income is misleading here. Even though it changed the first offer
relative to LoopAge's maximizing set on 23.1% of changed-onset visits,
it delayed the first different bill from 7.21 to 24.00 visits. Gap
through that bill 4.27 vs 1.29, later 4.82 vs 6.98. Four of 24 never
reached a changed bill. ArmAge vs Flat: +7.46 [6.07,8.85] changed
onset, +1.41 [−0.09,2.90] changed release. Six-cell ArmAge vs There
+1.28 [0.78,1.78], vs P17 Context +1.63 [1.23,2.03]. Exploratory
comparison; the winning baseline was not the proposed method.

**How a plan can pay itself for work it never does.** In coin 2,
on all 74 changed-onset visits with another visit to come, the
winning offer favored H now **only because** it could buy C next.
All 74 times it chose H again instead. Across 24 histories, 283/288
such C proposals were not followed. Count only a unique second
proposal, H selected outside LoopAge's winners on that same history,
and a next visit. Replay: `transfer.losses ROOT --deferrals`.
This explains a real failure mode, not every failure: third 3 got
no signal either, with **zero** such deferrals. No search for a
better multiplier. Compare ordinary age with a genuine external
clock and charge one rule across both causes instead.
