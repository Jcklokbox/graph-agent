# Which changes can be priced?

## P115 · is it necessary to shorten the entire memory?

[Local contradiction](contradiction.py). Reuse P113 open calendars,
validate all Borrow overlaps. Keep the two long-window terms and all
physical evidence. Allow a change of only one joint argument or sign.
On its own joint paid exposures subtract the fitted price of the
companion and a fitted constant. A rival must outperform the present
convention in squared loss. LastVotes uses only the last 32 joint
exposures, not steps. Amendment considers all suffixes and pays half
the log number of joint exposures extra. Both pay log(4*(width+2))
for a different convention. This is an in-sample heuristic, not a test
at nominal confidence. No new commands, dates or markers provided.

Keep every P113 criterion. Require at least +5 pp vs Borrow on the
middle 64 after the first change at both rhythms, unchanged direct
cash and late performance within 5 pp, expected pay within .10 per 100
in every law and rhythm. Recovering speed by forgetting where a signal
now matters is not enough. Record either outcome and do not tune
window lengths here. Exposureclock checked, cap 1,200 s.

### P115 · most of the gain fits in 32 relevant observations · 03:27 UTC

[Exposureclock](results/exposureclock.json), c50a83e, 288 lives,
2,211,840 paid steps, 18 repeats, 208.04 s elapsed, 1,176.77 child
CPU s. All 96 common Borrow histories reproduced.
[Calendar results](results/exposureclock-matched.json).

| % | Out, next 64 | Out, late | Back, next 64 | Back, late |
|---|---|---|---|---|
| Borrow | 59.08 / 57.42 | 80.60 / 81.51 | 69.82 / 69.82 | 86.59 / 86.59 |
| LastVotes | 68.85 / 72.07 | 83.59 / 84.90 | 74.22 / 72.66 | 85.81 / 85.81 |
| Amendment | 72.56 / 74.02 | 85.16 / 83.46 | 75.98 / 74.71 | 86.59 / 86.59 |

Plain / changing rhythm. **Both adjustments passed on these
spent cases**. Outward change: Amendment over Borrow +13.48
[6.97,19.98] and +16.60 [9.49,23.72] pp. LastVotes +9.77 and
+14.65 pp. This is not immediate, even Amendment made just
51.56% correct in the first 48 under drift. With return and drift,
gain for the whole life +.037 [.016,.057] per 100; constant
law −.015 [−.036,.007]. Roughly .427 ms/step vs .422 original.
Faster reaction on these delayed questions, very little financial
difference and no clear need to infer a precise date of change.
Do not tune the 32 or extrapolate beyond this schedule.

## P116 · which fact matters, on THIS occasion?

An external reader challenged the slow change itself. The previous
study was inside the supplied class and a thousand recent frames
can displace a law, without understanding an occasion. In
[Switchboard](switchboard.py) an anonymous advance cue c predicts
a fresh sign exactly as u predicts v. During separate service and
160 initial joint offers it has no effect on price. During the next
224 offers the 24-unit service on a meeting may use u instead of k
on positive cues, on negative cues, or never. From then on, k again.
The same signals, positions, changes of sign and draws for matched
commands under the three laws. Sixteen new open calendars as before;
no law, time, role, or edit supplied to the policy.

Borrow is unmodified: predict close to half where k and u conflict
if change is per-ticket. As a **simple statistical rival** add one
regression stump to one learned joint term. Search every current bit
as split and a single signed current or nominated input per leaf.
Either reuse the price magnitude or fit it per leaf with ridge.
Subtract the forecast for the other contribution, use an in-sample
search fee. No specific test, sign or pair programmed, but the
stump family itself covers the exact switch. Up to eight unresolved
arguments in joint projection, previously five.

Primary: on each conditional law, require ≥65% late on conflicting
offers, ≥60% on each cue sign within them, ≥10 pp over Borrow
on conflicts, ≥65% on edited conflicts and ≥40% of opposing pairs
both right when only the cue changes. Measure the last 96 conditional
offers and all 16 edits of p,k,u,c at the last one. With a useless
cue require ≥70% late, ≤20% false flips; with equal signs ≤20%
false flips throughout those edits. Require ≥70% on initial and
returned decisions (last 64 of 160 each), single controls, and cash.
Report cost and weak spots. Don't average across easy and hard cells
or present a fitted stump as the discovery of a general principle.
Switchboard checked; cap 1,200 s.

### P116 · almost seventy percent can still mean a coin toss · 03:31 UTC

[Switchboard](results/switchboard.json), 2eef12c. 144 lives,
1,105,920 paid steps, 18 repeats, 184.14 s / 1,063.04 child CPU s.
Verified 96 pairs through 414,432 choices including 3,072 edits.
[Calendar results](results/switchboard-matched.json).

| % | Late | Conflict | Negative cue | Positive cue | Edited conflicts | Both signs right |
|---|---|---|---|---|---|---|
| Global | 69.01 / 68.95 | 49.94 / 49.67 | 77.12 / 22.85 | 21.64 / 77.57 | 50 / 50 | 0 / 0 |
| Fixed stump | 69.47 / 70.38 | 50.80 / 53.64 | 73.71 / 31.64 | 30.69 / 77.26 | 53.12 / 53.12 | 6.25 / 6.25 |
| Free stump | 69.08 / 68.95 | 50.08 / 49.67 | 77.12 / 22.85 | 22.16 / 77.57 | 50 / 50 | 0 / 0 |

First / second rule in which positive / negative selects u.
**Clear failure**, including the proposed simple rival. Global accuracy
when the cue has no role: 88.15%, no false flips in that edit control.
The fixed stump gains .86 [−2.52,4.25] and 3.97 [−.77,8.71] pp on
conflicts but no convincing change in income. About .71 ms/step.
The space includes the correct rule. That does not make it selected,
affordable or effective. Check what information was actually present.

## P117 · did those same commands earn enough evidence?

[Two readers](privilege.py), explicitly privileged. Both know the
physical roles and three possible laws, prior 1/3, true dates, lags,
signs, amounts and onset, **not** the realized law. Before each
actual conflicting offer, predict the higher-value command using
only earlier observed payments on the actual trajectory. Use exact
integer likelihood weights. One subtracts no hidden noise: compute
the full Bernoulli probability including the companion service.
The other ignores the second contribution and scores the joint
24-unit service against 1/2. Use fresh observations of unequal
arguments only if the extra charge was really opened and the
corresponding payment has arrived. No actions given back.

My expectation is ≥85% late conflicts from the informed reader,
even on the actual trajectories of the global model. If so,
insufficient information in the bills **given these hints** is a
poor account of the learner's remaining errors; this would neither
prove the labels are learnable nor bound a different policy. Check
every factual payment and the late metric against P116. Readout
only; cap 240 s.

### P117 · informative observations, costly search · 03:33 UTC

[Readout](results/privilege.json), ebe963b, all 144 tapes,
1,105,920 payments independently priced and the original late
conflict scores checked; 4.63 s / 4.61 CPU. On Borrow histories,
after 64 conditional offers both laws had 15.50 informative bills
on average. Before the last offer this had grown to 55.38 / 54.81.
Late conflicts: full reader 99.44 / 100%, even ignoring the companion
97.78 / 99.58%, actual commands 49.94 / 49.67%. Early full reader
77.69 / 81.48%. Before the final offer on all 32 histories the
correct law had at least .95 posterior weight with all hints.
On the useless-cue control both readers reach 100% late. The crude
reader does not require exact cross-term prices. Both need the
coding, dates and a three-law prior. The remaining gap cannot be
blamed simply on missing bills in that three-law problem; estimating
the wiring, retaining the evidence and competing with unrelated
conditions are different problems.

Verified private evidence: `graph-agent-transfer-evidence-47.zip`
(1,463,516 bytes), SHA-256
`91d64d14f4ac57d6371b1530a8266d7ad5580799d90779a935d6e91314180583`.
See [recovery](../docs/RECOVERY.md).

## P118 · pay for one exception rather than two new leaves

[Override](overlay.py). Revisit P116, no new calendars. Keep one
leaf identical to the fitted Borrow model. On the other, allow a
change to any current or nominated argument or sign, with no
additional coefficient. This reduces rather than expands the class
of fitted exceptions. Compare the previous squared-loss approximation
to the log score of a bounded payment; clip at half an unseen count
at each end. Both use the same penalty for two terms, every possible
active test, polarity, argument and sign. The companion forecast is
fitted, not given as in P117. No cue or switch date supplied.

Keep all P116 criteria, including both cue polarities and paid
performance on conflicting cases. Compare the two scores and verify
the common Borrow cells. A positive result would apply to spent
cases only. If it still fails, prefer isolating the missing evidence
or rejecting this local exception to adjusting its threshold.
Overlay checked; cap 1,200 s.

### P118 · a partial correction still missed the cue · 03:38 UTC

[Overlay](results/overlay.json), edbe3a9. 144 lives, 1,105,920
paid steps, 18 repeats, 184.46 s / 1,058.25 CPU. All 48 P116
overlaps reproduced. [Matched](results/overlay-matched.json).

Squaring residuals and allowing only one new leaf raised late
conflict scores to 60.96 / 61.00%. Log score to 68.77 / 67.19%,
up +18.83 [11.05,26.60] and +17.52 [10.14,24.90] pp over Borrow.
The weaker cue sides reached 59.32 and 55.96%, both below 60%.
On edited conflicts 71.88 / 67.19%, both choices correct in
43.75 / 34.38% of pairs (second below the 40% floor).
**Not a pass** despite clear evidence of a change on the conflicts.
Income gain +.008 [−.009,.026] and −.004 [−.015,.008] per 100.
No score or income change when the cue has no role. Separate the
size of the search from whether the inputs can be forecast at all.

## P119 · what could I know in time to use it?

Try a prior that can be computed before any special bill appears.
At the previous physical fit, which inputs were predictable one
step ahead under either command? Use complete nonconstant tables
without an action coordinate or outstanding corrections. Shortlist
these destinations only for the **new conditions and arguments**
of a conditional exception; keep the two nominated price arguments.
Do not censor the underlying search for a normal price.
[Preview](visible.py) uses this prior and the P118 log score.
Cheap tests the full set but undercharges it at exactly the
shortlist rate. This is intentionally generous to the broad search.
A win over the full-cost model alone cannot show the shortlist helped
for any reason other than lowering the fee. Keep LogOverride as an
overlap control. Every controller keeps its own actual payments.

Require the same absolute P116 criteria and ≥10 pp over global
Borrow on each conflict mean (matched saved P116 baseline). To
attribute an advantage to focusing require ≥5 pp over Cheap on
both conflict means with no loss >5 pp on the useless control or
the return and no loss >.10 income per hundred in any law. Cases
are spent. A newly focused search must later face fresh sensory
wiring, not only a new random assignment of bit positions.
Preview checked; cap 1,200 s.

### P119 · both passed; the shortlist was not necessary · 03:42 UTC

[Preview](results/preview.json), 24fa45e. 144 histories,
1,105,920 paid steps, 18 repeats, 192.13 s / 1,106.10 CPU.
The 48 LogOverride cases matched P118. These are spent cases.

On the two switch laws Preview scored 73.42 / 74.52% on late
conflicts, up 23.48 [15.65,31.31] / 24.85 [16.86,32.84] pp on
Borrow. Its weaker sides scored 66.84 / 69.77%. Edited conflicts
73.44 / 70.31%; opposing pairs both right 46.88 / 40.62%. False
flips on agreements 3.12%, on useless cues 0. Initial, returned,
single, cash and useless controls all ≥85%. But the full search
at the same price passed too: 74.88 / 73.25% on conflicts, 53.12 /
40.62% opposing pairs. Preview's margins −1.46 [−4.21,1.30] and
+1.27 [−.69,3.22] do not meet 5 pp. A smaller fee is a serious
alternative explanation. [Matched](results/preview-matched.json).

Preview vs Borrow earned +.014 [.002,.027] / −.002 [−.019,.014]
more in expectation per 100 steps; vs Cheap +.027 [.003,.052] /
+.034 [.011,.056]. No material lifetime gain over Borrow.
