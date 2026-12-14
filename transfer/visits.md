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

## P20 · weather or work?

**Opened 19:42 UTC.** P19 rejected paying for a future investigation
based on an unexecuted promise. Keep command age (simpler) and edge
age (may reveal that a once useful correlation broke). Does the
command really change the next price, or is it merely a marker of
a recurring season? New open schedules, not a sealed release.

[Seasons](seasons.py): 3 instruments × 16 calendars × four tasks ×
two twins. Same live opportunity as P17, but the passive world now
has a **common** schedule fixed in advance. No policy-specific yoke
or forced command. External H prices alternate 45 and 95 with a
random phase (fast), or follow a random nearly balanced 7- or
11-visit cycle (odd); C always costs 25 for its receipt. Passive H
is strictly better on every visit. Live H pays 95 after C, 45
otherwise. In the fast case *alternating C on low days and H on high
days* can produce exactly the live income while giving up 10 cents
per visit relative to always buying H in passive. Exact test included.

- For each period class, live stays live or becomes passive; passive
  stays passive or becomes live. Independent days per task, identical
  exogenous script and actor seed within each pair. The occupation
  index advances by visits, not intervening actions. Validate the
  common history up to the first actual different bill and censor
  uninformative histories. Dynamic-program regret on live phases;
  passive regret to H on that visit. Also report after-cut advantage
  vs buying only H **starting at the same entry state**, not from
  a sequence of states obtained by the subject paying for rest.
- [WeatherEdge](weather.py) scores periodic estimates (periods 2…6)
  vs the previous-command forecast on **realized** bills, before
  learning that bill. Use the same pooled pseudocount, fading by .95
  per site visit for the log lead, scaling by the pooled meter estimate.
  Only if a period beats the action prediction by more than log(5)
  does it replace the two-visit offer with the immediate forecast
  and ordinary age. This is an alternative forecast, not a causal
  test. Odd is deliberately outside its candidate set. WeatherArm
  uses the same veto on ArmAge. Record both invocation and decisions
  outside the unmodified policy's choice on exactly this history.
- Rival: EdgeAge without the veto. Include ArmAge, WeatherArm,
  Context, There and PlainAge (one ordinary immediate-price row).
  Main prediction: WeatherEdge vs EdgeAge gains ≥2 cents per
  post-cut visit **on live → fast passive**, and faces no cell
  worse than −1.5 against that baseline. To keep the extra machinery
  require also ≥0.5 on the eight-cell mean vs both unmodified age
  rivals; no loss >1 overall or on background vs EdgeAge. Report
  changed and persistent active income, first evidence, regret,
  and actual forecast interventions. No compensation by old tasks
  for missed new conditions. Use equal area and task weights within
  calendar and descriptive ±2SE as before.
- If falsified, keep the cheapest adequate alternative and seek an
  explanation for inquiry itself (which price to disturb), not a
  period search. Whether positive or negative, the next important
  test is **one** learner with multiple unfamiliar demands. Cost cap
  1,200 s, `transfer.study seasons checked`; mandatory repetition.

### P20 decision · 19:47 UTC

**Keep the competing-clock mechanism as a bounded result.** The
proposed WeatherEdge met all its point rules. This does **not**
make it the best policy or show general detection of exogenous
change. [Results](results/seasons.json), [cost](results/seasons-cost.json),
revision `1e9c89c2cd54231c7b7ce1039cfc5d85684de228`. 2,688 lives,
1,462,804 steps, all 1,344 pairs eventually distinguished by a bill;
56 repeats, 30,562 steps, 33.68 wall / 193.02 child CPU seconds.

| Post-cut expected cents | Fast live → same / passive | Fast passive → same / live | Odd live → same / passive | Odd passive → same / live | Mean | Both phases | Background | All earned | ms/step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PlainAge | 46.74 / 66.53 | 66.78 / 46.49 | 46.46 / 67.72 | 67.46 / 46.41 | 56.82 | 17.97% | **78.01** | 70.93 | .008 |
| There | 55.78 / 59.65 | 66.66 / 50.89 | 55.96 / 62.59 | 66.54 / 51.19 | 58.66 | 46.35% | 75.17 | 69.84 | .013 |
| Context | 56.35 / 64.58 | 67.87 / 48.76 | 56.62 / 64.07 | 66.84 / 49.04 | 59.27 | 56.51% | 77.51 | 71.42 | .700 |
| ArmAge | 57.61 / 51.41 | 68.14 / 52.37 | 57.87 / 60.58 | 66.47 / 53.71 | 58.52 | 69.01% | 76.69 | 70.94 | .021 |
| EdgeAge | 55.82 / 61.28 | 67.51 / 51.46 | 55.71 / 63.37 | 67.34 / 51.48 | 59.25 | 54.17% | 77.05 | 71.30 | .021 |
| WeatherArm | 57.56 / 64.68 | 67.63 / 54.97 | 57.75 / 62.46 | 66.94 / 53.41 | **60.67** | **70.05%** | 76.71 | **71.45** | .042 |
| WeatherEdge | 55.78 / 64.82 | 67.20 / 53.22 | 55.72 / 64.06 | 67.51 / 51.31 | 59.95 | 54.95% | 77.02 | 71.39 | .041 |

“Both phases” keeps P17's ≤5 gap on the final 16 of each phase.
WeatherEdge vs EdgeAge earned **+3.54 [2.36,4.73]** on live → fast
passive, with +2.32 / +4.66 / +3.65 across regions, positive in 44/48
pairs. Visits before a different bill 4.79 → 3.08, and loss vs always
H 8.73 → 5.19. In the reverse switch 6.44 → 8.16 earned **above**
always H. Worst of eight differences −0.32. Mean +0.70 [0.47,0.94]
vs EdgeAge, +1.43 [1.08,1.79] vs ArmAge. Overall expected +0.12
[−0.01,0.24] vs EdgeAge. Background −0.03.

On live → **odd** passive, WeatherEdge vs EdgeAge +0.69
[−0.75,2.12]; worst individual example coin 2 −14.07. Invocation
74.86% on fast vs 9.29% odd; actual changed choices **15.50% vs
2.07%** (equal-weight cases). [Extra replay](periods.py) of changed
worlds verified 208,972 actions (8.31 CPU seconds). Among 4,280
fast target visits, the true period 2 won 2,878 times, changing 549
of the 670 decisions altered by any period. The exact frequency
is in the candidate set. Prediction, not proof of causal reasoning.

**Counterweight.** The ordinary-arm variant was stronger on average,
+0.72 [0.48,0.97] vs the proposed rule. Against its own unmodified
baseline it recovered +13.27 on fast release. Against **Context**
that is only +0.11 [−0.70,0.92], and on odd release −1.61
[−2.96,−0.26]. On the other hand, converting passive to active gives
+6.20 / +4.38 vs Context. All three have overall expected income
71.43 (rounded). The premium for the period set is 20 additional rows
per sensory address and about twice the measured per-step cost of
the simpler age rule. Keep as a comparator, do not add it by default.

Next: can one policy use an earlier observation and the consequence
of a past command at **the same decision**? A memory that can answer
the right question but cannot prepare for it is not sufficient.
