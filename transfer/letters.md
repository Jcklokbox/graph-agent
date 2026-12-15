# Remembering a sign and buying a chance

[Current direction](README.md). These are completed open studies, not live instructions.

## P74 · force two skills into one decision

A specific weakness survived every short/long check: a costly
mechanism may be dormant exactly where the other one works.
Do not build another menu of special cases or call this a
joint capability. Make the **same sign** essential to a delayed
bill and to deciding whether to buy a second offer. Start from
the two old open designs. Keep the untouched Bargain and Field
tests as separate guards; this is a new diagnostic, not either
old success counted twice.

Proposed intervention before coding: retain the second signed
quote (worth 25) but read its direction at the present time,
one step ago, or the last time an identified light was on.
The light itself is available as one of the anonymous signs;
neither its index, role, memory, timing nor command orientation
is told to the learner. Keep the case where it was irrelevant.
The first signed quote (worth 21), price delays and simultaneous
purchase logic stay. Avoid forcing the first sign opposite to
the hidden one: that would put the answer back on the display.
With independent signs include both actual conflicts and
agreeing controls. Preserve separately learned and then jointly
applied mechanisms, and their observationally equivalent first
exception.

Hypothesis: price a remembered sign just like a raw sign using
the observed command innovation on each candidate delayed bill.
Test the same memory with no future offer valuation, the same
price mechanism with only current readings or fixed offsets,
and the prior long incumbent. Reject a solution if the rival
does as well, pricing improves without appropriate sacrifices,
or it breaks the previous achievements. Before paying, freeze
the exact costs and comparisons and check a cheap artificial
known-answer case. No real learning outcome for P74 yet.

### P74 · Mail · registered 23:55 UTC

[Mail](mail.py), namespace junction:open:post-1, two placements
of the 3- and 11-step charges × four open calendars × Now, Recent
and Letter × continuation or exception. Same underlying signs,
money coins and orientation across all three tasks. The physical
display is independent of commands except for learnable changes
in supply. Use the previous T at any most recent positive D
(strictly before now) for Letter; T[-1] for Recent, T now for Now.
A fair bit replaces the old spare sensor. T and S remain independent
at openings. Both cash terms always open there.

At an opening either the commands agree (loss 92 to change, keep)
or they differ (loss 8). If they differ, and Q says there is to
be another strong offer, choose the command named by T*. This
is Save when the purchase command differs. Otherwise buy the
weaker service two steps on, worth 21 on average. This is Buy
when it requires giving up the currently better command. This
calculation is unchanged if the future T* is already known,
since the future S is independent. A different wiring of previously
unseen joint effects reverses the purchase command on Trick.
All figures are in expected cents. Local gap additionally charges
foregone value on ordinary steps along the *factual* path. It is
not oracle-policy regret. No overlapping openings within two steps.

[Postal](postal.py) uses the [same fit](station.py) to price
observed signs, previous signs, and signs at the last occurrence
of either value of each sensor up to 16 steps back. One present
literal can gate each quote. 312 signals × 25 gates including
unconditional × 16 lags; search fee = log(number of alternatives).
Center the command innovation using the actual exploration policy.
Use a window of 1,024 complete rows, wait 15 more bills, refresh
every 128. Keep at most two quotes on distinct lags. Price future
availability using P60 tables; treat unresolved signs (including
memories) as independent fair, not known to persist. Envelope
drops physical learning and planning. Present keeps only present
signs. Clocked keeps fixed lags 0–16. AllRows is P60 unchanged.
All five use the same exploration. No service labels or instructions.

Local target, averaged by calendar and checked separately on both
laws: when **only** the second service is open after the cut, at
least 76% on Letter. In the rare subset where T* disagrees with
both current T and previous T, ≥70% and ≥15 pp over Clocked,
with nonzero support on each calendar. Both Buy and Save ≥65%,
Buy ≥15 pp over Envelope and agreement ≥75%. Keep ≥75% on
the second service on Now and Recent. No hiding losses: show
the complete first tables (16 forks, identical across laws),
paired mean income and losses against the simpler controls, and
cost below 1.5 ms/tick. If a simpler control also meets the
behavioral targets, prefer it. Passing is only reason to pursue
the causal check, distribution shift and original protections;
failing is reason for the smallest separating diagnosis.

Six artificial tests, including a lag-five negative gated fractional
price, scalar cross-check of all bins of a toy matrix, exact physical
consequences and exhaustive choice comparison. One artificial life
and tape reprice per method. No real panel read before registration.
Use one BLAS thread (OPENBLAS_NUM_THREADS=1), NumPy 2.4.6,
CPython 3.11.18. 240 lives plus 30 repeats, wall cap 1,200 s.

### P74 · relevant memory, weak refusal · 23:59 UTC

[Mail](results/mail.json): 240 complete lives, 983,040 turns,
3,840 extra fork commands, 30 repeats. All 120 paired prefixes
including the early probes agree. Calendar means for Letter,
Carry then Trick. Deep: only the second offer is open, its
sign opposite to both the present and the previous sign.
These ordinary opportunities are on the policy's own path;
the joint opportunities do not depend on earlier actions.

| Account | Strong alone | Deep | Buy | Save | Joint | Income |
|---|---:|---:|---:|---:|---:|---:|
| AllRows | 50/51 | 47/51 | 86/88 | 13/11 | 59/60 | 58.44/58.50 |
| Present | 51/51 | 48/50 | 86/88 | 13/11 | 59/60 | 58.42/58.46 |
| Clocked | 57/57 | 35/32 | 85/87 | 14/12 | 61/61 | 58.76/58.82 |
| Envelope | 88/88 | 87/86 | 37/31 | 64/72 | 73/74 | 62.77/62.82 |
| Postal | 88/88 | 87/85 | 78/77 | **62/61** | 80/79 | 62.91/62.89 |

Deep support ≥37 each calendar. Deep +52.35 [44.39,60.30] /
+53.24 [43.38,63.10] pp vs Clocked. Buy +40.37 [23.95,56.79] /
+45.52 [34.24,56.79] vs Envelope. Agreement 87.17%. Postal
meets both Strong protections on Now and Recent (87–89%).
On Now it loses .45 and .47 cents to AllRows. On Recent it
loses .09 and .10 to Clocked. On Letter, +4.15 and +4.08 cents
vs Clocked but **+.138 [.102,.173] / +.075 [.001,.150]** vs
Envelope. Forward valuation changes behavior; it explains
little of the income here. .493 ms/step vs .099 without it.

For each of Now, Recent and Letter, **5/8** complete 16-answer
first tables on Carry, none on Trick. First paid Letter: 8/8
and 5/8; these are not contradictory because many openings do
not require knowledge of wiring. One Letter calendar (short 2)
saved only 13.64/15.79%. The 65% Save guard fails on both laws
and Recent Trick (60.83%). Do not promote.

### P75 · isolate the refusal failure

Use **only** the sixteen existing Postal Letter histories.
[Shadow](postcheck.py) restores each action's coin, changes
a read without retraining, changing prior charges or asking
for unchosen outcomes. Check exact tapes against P74. Count
exact recovery of each generating quote (sign, input, gate,
polarity, delay), the ordering of both prices, and same-coin
orders after ignoring projected gains. At retrieval flip T at
the most recent lit frame or the most recent *unlit* frame,
not all instances of a matching value. Denominators and
absences matter. This asks whether a command depends on a
past read, not what would have happened in another history.

If the raw inputs are right on ≥90% of Save steps but the
order of prices often inverts (≥15% of joint-quote Save),
test pricing error before changing the physics. If turning
off the projection alone restores Save by ≥10 pp, investigate
the competing menu. If retrieval is responsible, the edit
should flip ≥50% of Deep commands and the unrelated edit ≤5%.
A broad test or tuning is not justified on that diagnosis
alone. postcheck checked, cap 300 s, no new calendars.

### P75 · the right terms at the wrong relative price · 00:01 UTC

[Postcheck](results/postcheck.json) reproduced all 16 P74 Letter
tapes and 65,536 paid steps, with four repeats. No missing edit
on either law. Here pool opportunities *within* each law (not
calendar means). On 393/387 Deep decisions the edited source
flipped 75.06/76.74% of commands, the same bit at the most recent
unlit reading flipped none. On 516/530 Buy steps the paid choice
was right on 77.52/76.79%; no projected gain, 38.18/41.89%.
In contrast Save is unchanged at 61.84/61.78% of 532/518 decisions.

Both signed and gated price terms, including delays, were right
on **99.81/98.46% of Save steps**. Conditional on both, the sign
worth 25 rather than 21 had the larger estimated price just
64.60/64.71% of the time. Re-estimate the charges, not the memory.
This diagnostic does not show that any different estimator can
afford to separate the prices.

### P76 · quotes on the same bill

[One change](quotes.py): keep the randomized price search,
window, links, forecast and exploration. Re-estimate amplitudes
on the same settled bills, aligning each selected contributor by
its estimated delay. Use observed commands (the innovation has
the same sign) on their actual exposure instead of the exploration
innovation alone. Center both series, add unit ridge. Compare
**Clerk**, the two selected terms fitted together, to Alone,
one centered slope per term. Counterdesk does the same joint
fit as Clerk without a forward model. No unchosen rewards,
downstream prices or world coordinates. A missed or spurious
contributor, selection bias, passive correlations and nonstationary
prices all pose risks. This does not prove causal identification.

Same P74 calendars and clocks. Reject Clerk if P74 Letter guards
still fail, if either Letter Save is <7 pp above Postal, if Buy
fails to beat Counterdesk by 15 pp, or if mean income loses >.5
on any of the six cases. Recheck both actions on Now and Recent,
and the complete first sets separately. Do not let a large Buy
gain hide a lost refusal. If both solve this and Alone is within
2 pp on Buy and Save and .15 income in every case, prefer it.
No rearranging the primary. The economic roles of signs, rates
of retrieval and delayed payments must change before any wider
claim. Four synthetic tests including two fractional contributors
to the same bill at different delays. quotes checked, cap 900 s.

### P76 · pricing corrected, joint fit not necessary here · 00:04 UTC

[Quotes](results/quotes.json), 192 lives, 786,432 paid ticks,
24 repeats, 96 paired prefixes, all 48 Postal tapes exact.
On the exposed Letter challenge, Carry/Trick:

| Method | Buy | Save | Deep | Joint | Income | ms/tick |
|---|---:|---:|---:|---:|---:|---:|
| Postal | 77.50/76.85 | 62.03/60.88 | 87/85 | 80/79 | 62.91/62.89 | .505 |
| Alone | 84.05/80.98 | 79.70/72.76 | 87/86 | 85/83 | 63.05/62.99 | .503 |
| Clerk | 82.63/83.93 | 79.70/71.87 | 87/86 | 85/83 | 63.05/62.98 | .503 |
| No forward model | 27.07/28.91 | 75.14/72.77 | 87/86 | 75/74 | 62.89/62.86 | .109 |

Clerk passes this local hurdle. Save +17.67 [8.30,27.03] /
+10.99 [1.47,20.51] vs Postal. Buy +55.56 [39.83,71.29] /
+55.02 [35.29,74.74] vs Counterdesk, but total income
+.156/.127. Now and Recent Buy 71–80%, Save 76–78%.
Income difference vs Postal +.055 to +.136 across all six.
Full first intervention sets on Now, Recent, Letter: 6/8,
6/8 and 7/8; **none on Trick**, as with Alone. Still
15.79% Save on short 2 Trick Letter. Not a guarantee.

A cheaper explanation is still live. Alone differs by
>2 pp in some cells (+4.05 Buy on Now Trick, −2.96 Buy on
Letter Trick), so it missed the narrow tie rule, but income
changes ≤.028. The important contrast appears to be the
amplitude estimate, not synchronizing all contributions.
Keep both and the negative control.

### P77 · must the stored sign always win?

[Exchange](exchange.py). Fresh junction:open:reversal-2,
two placements of 2- and 9-step delays, six calendars each.
Source light probability .25, not .5. Both delays, sensor
order, answers and source roles remain unlabelled. Each law
runs in each of four price regimes. Total amplitude always 46.

* High: S now 21, remembered T 25. Low: S 25, memory 21.
* Raised: Low then High. Cut: High then Low. A single
  unannounced change at a random step 2,440–2,680. Check
  actual choices through the first different **paid** bill
  against the unchanged twin; retain absent differences.
* P74's first joint opening precedes the price switch; early
  behavior tests stationary recombination, not detection.
  Both physical laws remain identical through those probes.

On disagreement, switching away from the current favorite
costs eight. Buying future supply when no other offer arrives
pays 21 or 25. Buying when another offer already arrives pays
zero or four. Therefore the same rule for buying survives
the price reversal; the command worth giving up changes.

Strong still names the second service even when it is cheaper.
After the change date report correct agreeing opens (rest),
Buy (yes) and Save (no) at actual sacrifices, their first
512 and last 640 paid ticks, plus every disagreement with
the other service coming (premium). Income by settlement
date includes mixed bills. Require support in every category.
Aggregate the twelve calendar means.

Predict static price discrimination but costly adaptation.
Keep 65% Buy and Save on both unchanged tasks and both
physical laws, ≥75% agreement and ≥70% Deep. Require ≥15 pp
in Buy over no planning, ≥15 Deep over fixed time, separately
by wiring averaged across the two static tasks. No income
loss >.75 against those controls. Do NOT call it adaptive
unless both late actions also meet 65% under each change
and wiring, with ≤5 pp lost on full post-change joint answers
vs the static endpoint. Inspect the first 512 even if later
answers pass. Not a closed confirmation.

Primary Clerk, unchanged. Postal and Alone, Counterdesk
(no model) and Timer (same refit and model, fixed offsets
in place of events). Price and action clocks stay separate.
Twelve synthetic checks, including both sides of the
unsignalled change. Exchange checked, cap 1,200 s.

### P77 · can reverse priority; cannot quickly change it · 00:09 UTC

[Exchange](results/exchange.json), 480 lives / 1,966,080
decisions + 7,680 probes; 40 repeats. Both 240 physical and
240 price pairs matched through first exposure, 619,138
commands in the price prefixes, none indistinguishable forever.
No missing critical subsets. .90% of post openings lacked a
lit sign in the past 16. Clerk, Carry / Trick (%):

| Prices | Buy | Save | 512 early Save | 640 late Save | Post joint |
|---|---:|---:|---:|---:|---:|
| Memory 21 | 81/86 | 81/85 | 85/75 | 77/91 | 84.62/85.94 |
| Memory 25 | 75/74 | 83/83 | 87/85 | 81/81 | 84.13/84.25 |
| 21→25 | 82/81 | 58/59 | 33/32 | 78/77 | 78.03/79.69 |
| 25→21 | 82/86 | 51/55 | 25/18 | 74/84 | 77.37/77.98 |

Static test passes. Agreement 86.72%, Deep 87%. Across
static cases, Buy +60.52 [55.55,65.49] / +60.71 [54.86,66.57]
pp vs Counterdesk. Deep +37.54 [33.65,41.44] / +36.60
[34.27,38.93] vs Timer. No income loss to either. Yet only
+.087/.107 expected cents vs Counterdesk, at .517 vs .104 ms.
Complete first probes on Carry 11/12 low, 7/12 high; Trick
0/12 on both. Alone is within .015 income on every case.

**Reject adaptation.** Late recovery satisfies the guard,
but →25 loses 6.10/4.56 pp on post joint and →21 loses
7.25/7.96, including 29.97 [19.43,40.52] / 30.24 [19.07,41.40]
pp on Save. The unchanged or changed verdict concerns price
order, not sensor identity. Learning two close rates fast is
not the same as identifying the useful signal.

### P78 · independent objection: one switch can mimic this

An outside read of the original protocol before the next choice
(~80 s, no new lives) gave the exact shortcut for P74: if Q is
off and the purchase command equals S, take S. Else take the
stored T. No arithmetic. P77 changes the order of prices;
a priority switch between sources can *also* change its order.
This is not sufficient evidence for general planning.

First check the actual conjunction. [Latecross](latecross.py)
uses only P76 Letter, Clerk and Counterdesk. Rebuild the same
32 lives. In each of four consecutive windows of 160 steps
at the end, use the first opening whose source was 2–16 steps
ago. Freeze earlier payments, actions, estimates and coin.
For each S and the matching purchase command, cross T* at its
retrieval with Q now. The desired action is S if Q=0 else T*.
Necessity, not just accuracy: eight answers correct, none
changed by editing the more recent unlit T instead of doing
anything else, compare to disabling projection only. Edits
apply to the stored words at readout; not training.

Ask for ≥40% complete tables on each physical law and ≥30 pp
over no projection, plus ≥95% unchanged tables for the
unrelated edit. Compare rate of flips when Q=1 vs Q=0.
If this fails, narrow the behavioral claim. Whether or not
it passes, preserve the cheap price-threshold discriminator
as the final challenge here. No more variants of the price fit.
latecross checked, cap 300 s.

### P78 · the same decision uses both · 00:11 UTC

[Latecross](results/latecross.json) reproduced every P76
history in scope (32 lives / 131,072 decisions), plus
3,072 late queries, 512 early fork actions; eight repeats.
Four late openings per calendar, eight calendars per law.
The interventions in one opening are NOT independent lives.

Complete eight-answer tables, Clerk: **21/32 Carry, 15/32
Trick**. Disabling projection at the same instant: **0/32 and
0/32**. Counterdesk, also trained without it: 0/32 both.
Unrelated edits changed none of Clerk's 64 tables. Flipping
the remembered sign with Q=1 changed 42/64 and 34/64 orders,
with Q=0 just 0/64 and 4/64. Some calendar arms were entirely unsolved, several more
partly lost (full coverage by calendar: Carry 4,3,4,3,0,3,3,1;
Trick 4,3,0,3,0,2,3,0). This passed the local conjunction
check, not the arithmetic challenge.

P74–77. Verified private evidence: `graph-agent-transfer-evidence-31.zip`
(2,167,406 bytes), SHA-256
`6633bcbf0077622a87124f467fba9e3452101005e54da0fd343b284b03b4f74f`.
See [recovery](../docs/RECOVERY.md).

### P79 · value or priority?

[Spread](spread.py), original P74 schedules on 16 fresh
calendars (two delay placements × eight) with the same lamp
frequency .5. Two price pairs cross the threshold while
**maintaining the order**. Narrow (23,27): pay 8 to gain 23.
Wide (18,32): pay 28 to gain 18, so never do it. Both use the
same sensors and coins, not the same actual histories.
On the exact disagreements where buying costs something and
Q is off, compare percent spending on Narrow to percent
declining on Wide. Here the historical field buy is correctness
on that subset, not the rate of purchase. The spend and decline
fields name actual commands. Save still means no redundant
payment when Q is on.

Unchanged Clerk vs separate refit Alone, Counterdesk and an
[ordinal shortcut](rankquote.py) on the **same physical learner**.
Ranked keeps sign and order but sets magnitudes to a fixed
4:5 before valuing the future. It does not receive the identities
of S, T or Q. If the gain comes from mere priority, it can match
Clerk. Counterdesk can succeed on Wide by never planning.
Require on both physical laws: Clerk ≥65% on each critical
choice, ≥15 pp over Ranked for Wide and over Counterdesk on
Narrow, ≥65% on Save and ≥70% on Deep. Check first tables,
agreements, price of mistakes and total income with paired
uncertainty. No general or economic superiority claim. A
failure goes in the record, not another price search. Then
return to earlier skills, short lives and cost. spread checked,
cap 900 s.

### P79 · refusal depends on the spread · 00:16 UTC

[Spread](results/spread.json), 256 lives, 1,048,576 decisions,
16 calendar clusters, 65,536 repeated actions. Clerk passed
the prespecified contrast against priority alone. Same command
sets, same ordering of prices; different optimal answers.

| Law | Narrow spend | Wide decline | Save N / W | Deep N / W |
|---|---:|---:|---:|---:|
| Carry | 81.44 | 85.06 | 85.68 / 88.61 | 88.60 / 88.69 |
| Trick | 80.56 | 86.12 | 84.43 / 88.71 | 89.53 / 89.36 |

Against the nonplanning Counterdesk on Narrow: +62.38 pp
[56.94,67.81] Carry and +64.68 [59.06,70.29] Trick. Against
Ranked on Wide: +61.96 [55.36,68.57] and +67.45
[62.30,72.60]. [Paired intervals](results/spread-matched.json)
are descriptive. Expected pay +.16 and +.13 per 100 vs
Counterdesk on Narrow, +.15 and +.11 vs Ranked on Wide.
The other halves do not improve: Counterdesk already refuses
well on Wide; Ranked actually buys more often on Narrow.
Alone is within one pp on both comparisons: **joint refitting
is not necessary here**. Clerk costs .512 ms/step vs .105
without planning.

First complete tables 9/16 and **0/16** on Narrow, both 12/16
on Wide. No rescue of P77 or of the initial reversed wiring.
This excludes the stated priority shortcut, not a learner
of a narrower threshold. Stop price experiments.

Verified private evidence: `graph-agent-transfer-evidence-32.zip`
(650,782 bytes), SHA-256
`488c52522af861aa3e85ba6cde6995e7ed6360dc4b0236e17309456df4afd1f9`.
See [recovery](../docs/RECOVERY.md).

## Mechanism checks after the open studies

### A stronger arithmetic check on Exchange · exposed P77

Any adaptation rate should charge needless changes too.
Compare low vs raised and high vs cut on **exactly** the same
openings after the unannounced pivot, when signs differ and
another service is arriving. These are the premium observations,
not the narrower no subsets, which would change with the price.
S and T* disagree, so the correct command is opposite in the two
worlds. Exogenous information, supply opportunities at those ticks
and calendar match, not necessarily the whole histories.

[Paired bounds](twins.py), no more lives: if p of n and
q of n commands are correct in the two worlds, at least
max(0,p+q−n) and at most min(p,q) are right on BOTH. Compute
within each calendar before averaging, not on global rates.
The count n is reconstructible: the two no_n subsets at either
wiring under Low and High partition premium. So do both wirings
under any one price. Both reconstructions and integer hits checked.
1,191 paired questions on 12 calendars per comparison; the
questions recur across the comparisons.

| Baseline → change, law | Clerk mean % | Clerk both % | Timer both % | Counterdesk both % |
|---|---:|---:|---:|---:|
| Low → Raised, Carry | 69.14 | 38.28 – 52.95 | .10 – 11.46 | 43.92 – 57.47 |
| Low → Raised, Trick | 73.36 | 46.71 – 61.31 | .00 – 11.36 | 45.42 – 60.88 |
| High → Cut, Carry | 68.01 | 36.03 – 51.71 | .10 – 11.97 | 36.74 – 53.18 |
| High → Cut, Trick | 68.81 | 37.62 – 54.28 | .00 – 11.87 | 38.36 – 55.07 |

These are logical bounds, NOT confidence intervals. Even the
best consistent pairing for fixed offsets (Timer) falls short
of the worst for Clerk in all four comparisons. Counterdesk does
not need forward valuation here. The mechanism with the appropriate
memory responds much more often; prompt recovery is still false.
Recalculate directly from the published cells: `python -B -S -m transfer.twins exchange`. Use optional
`--from-open EXCHANGE_DIRECTORY` to count actual action pairs.

If prices **never** change, comparing Low and High on these
same questions gives Clerk 64.67–76.72% and 67.97–81.68% on
both worlds. These **lower** bounds exceed either corresponding
**upper** bound when prices change.

Apply the same check to P79 (`python -B -S -m transfer.twins spread`).
Spend when Narrow and decline when Wide on the very same opening.
1,106 (Carry) or 1,099 (Trick) matched opportunities.

| Method | Carry both % | Trick both % |
|---|---:|---:|
| Clerk | 66.51–80.11 | 66.68–78.52 |
| Alone | 66.41–80.01 | 67.49–79.33 |
| Ranked | 8.64–23.10 | 4.69–18.67 |
| Counterdesk | 6.09–19.07 | 2.57–15.88 |

In **each** of the 16 calendars under each law Clerk's minimum
exceeds both simpler opponents' maxima, by at least 6.06 points
(up to rounding), not Alone's. These are not action pairs under
identical histories. What stays fixed is the economic question.

The runner returned. A standard-library Python check matched
the public calculation, then reading the original action logs
for Spread and Exchange (0.89 and 1.47 s elapsed) gave actual
both-correct rates. On P77 they equal the listed **lower** bounds
to the shown precision for all four triples, also both static Clerk
comparisons. On P79, Carry / Trick: Clerk 66.51 / 66.68%, Alone
66.41 / 67.49%, Ranked 9.05 / 5.28%, Counterdesk 6.09 / 2.57%.
Shared exploration coins can couple errors; these are paired
outcomes on these tapes, not independent marginal probabilities.

### A lower limit on adaptation time, not on the observed tapes

Consider the **probability model** of Exchange, with independent
hidden payment coins, conditional on a schedule. Not a claim
about PRNG internals or accuracy on 12 previously seen calendars.
Compare no change vs reversal at a possible date, equal prior.
Give an ideal observer the date, the two laws, the initial state,
physical state up to the current decision and past commands, but
no payment coins or future outcome. Fix the decision time by the
external schedule, not by observed bills or success in reaching it.
Only the paid bill distribution differs. At a fixed opening
where the optimal command must flip, answering correctly in
expectation over these two hypotheses requires telling them apart.
This does NOT bound the score on the changed case alone.

Time t means the command t steps after the potential change.
The price in a command at t=0 first affects the bill at 2, which
reaches the agent at 3. The second term arrives at 9 and can
first be used at 10. Thus u=min(7,max(0,t−2)) mixed bills and
v=max(0,t−9) bills with both terms subject to change are visible.

Here is an explicit **more informative** experiment. Independent
draws, ordered outcomes, entries in hundredths. Rows are the
unchanged and changed hypotheses:

| Period | Earlier price | Unchanged | Changed |
|---|---|---|---|
| Mixed | 21→25 | 46,50,4 | 50,50,0 |
| Mixed | 25→21 | 54,42,4 | 50,42,8 |
| Later | either | 46,54 | 54,46 |

Why an upper bound? For any shared history and next chosen
command, let x and y be the two already-issued signed exposures
(−1, 0, +1), in settlement order. Earlier price a, later b,
a+b=46. Before any change the bill probability in hundredths
is p=50+ax+by. Under change it is q=50+bx+by during the mixed
interval and q=50+bx+ay thereafter. For mixed x=1, convert
the three outcomes into success with probabilities 1, (p−r)/s,
0, using the first two entries r,s of the unchanged row.
For x=−1 use the complement rule on −x,−y; for zero use p/100.
For later bills choose two probabilities whose sum is
(p+q)/100 and difference (q−p)/8. All are in [0,1] in all 36
cases, reproducing p and q with the **same** rule for both
hypotheses. Apply this construction sequentially, including
actions based on earlier replies. A policy could be simulated
using the stronger channel, not vice versa.

For these ideal draws with equal priors, take the more likely
hypothesis for every outcome string. Group by counts: best
accuracy = 1 − ½ sum of the minimum string probabilities.
Integer arithmetic; [calculation](ceiling.py).

| Elapsed steps | Earlier price rises | Earlier price falls |
|---:|---:|---:|
| 2 | 50.00% | 50.00% |
| 3 | 52.00% | 52.00% |
| 16 | 65.36% | 62.24% |
| 32 | 70.32% | 67.29% |
| 64 | 76.41% | 73.82% |
| 128 | 83.60% | 81.72% |
| 512 | 96.88% | 96.50% |

Even this observer cannot reach **80%** before 92 or 111
elapsed commands respectively; for 90%, 232 or 257. Necessary,
not sufficient. This does not explain all of Clerk's delay:
the ceiling grows loose by 512. Do not demand instantaneous
recognition or infer a universal limit on learning.

### Tightening the ceiling on the actual opening schedules

The preceding result ignores whether the prices can even
contribute to a bill. A further arithmetic check was committed
to outside the checkout at 00:43 UTC: reconstruct the exposed
schedules, require exact support, keep only if the mean 80%
crossing shifts by ten or more steps. No new agent or paid life.
Observed bills and commands do **not** enter the bound.

The other service is available exactly when it was queued two
steps before. The first is either controllable (always grant
availability in this relaxation), or fixed by the exogenous
switches, orientation and spare bits. See [available](supplylimit.py).
At each mixed bill the later exposure has not changed yet.
With both terms possible keep the stronger channel above. With
the early term alone, use its 71/75 Bernoulli comparison (or
75/71 if it falls). A negative charge complements both answers;
absence can be simulated independently. With only the late
term during that period, there is no information. After both
can change, keep 46/54 when both are possible, the appropriate
71/75 or 75/71 when only one can occur, and no draw when neither
can occur. Conditioning on schedules, not on future success,
is essential. This is still an intentionally generous channel.

Rebuilt the twelve schedules independently and checked the
1,191 openings with incompatible targets, local counts, both
wiring and price assignments against the original cells.
Numerical search followed by exact **integer** verification of
both sides of each proposed crossing. The information can only
increase by seeing another draw. Earliest step when the resulting
upper bound on equal-prior accuracy can reach 80%:

| Early contributor | Any ticks assumed active | Min / mean / max of the 12 crossings |
|---|---:|---:|
| rises | 92 | 146 / 168.08 / 182 |
| falls | 111 | 169 / 183.17 / 195 |

This is an average of times, not the time at which an average
crosses. Run `python -B -m transfer.supplylimit` with
`PYTHONPATH=development:.`. Exact certificate verification took
3.48 s wall. 21,600 small direct comparisons with brute-force
overlap also agreed. An independent mathematical check confirmed
the preceding schedule-free channel and first 80/90% crossings,
not this additional calculation. All bounds are for fresh random
bill coins under the specified probability law. A fixed seed
or an outcome-dependent choice of the question is not covered.
