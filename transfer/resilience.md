# Which mistakes should change behavior?

[Current record](README.md)

## P47 and P48 · test the price of the random part

The first correction is not an extra gate. P44's last forced-action
diagnostic: derive the random number for every choice from its exact
seed. Below .125 the chosen action is 1, above or at .875 it is 0,
whatever the measured price. Check against the actual tapes; group
Bellman losses by whether the command could possibly change when
its bid changes. On 16 Live/Reverse task-calendars per law, the
24.69% fixed-draw positions account for 87.0/86.5% of Wake's losses
(Voucher 87.6/87.2%). Exposed accounting, 4.44 CPU s on 256 lives.
Some draws force the optimal command and some would have been
tied anyway; removing exploration can also remove future knowledge.
Not a counterfactual estimate of the recoverable amount.

Hold the learner fixed (Reconciled, not a world switch). Reopen
the entire old Pulse and Junction populations for develop-only
tests. Compare to its own historical exploration and the original
two-lag account on Pulse. Current exploration on a non-tie is
1/8. **Greedy** removes it (the centered estimator can then
starve or the evidence expire). **Frugal** holds it at 1/40.
[Margin](risk.py) uses command expectation
q / (|q| + .5 / sqrt(memory)), using its own signed bid q.
**Alarm** adds only a retirement of outdated prices. Compare the
bills actually earned to their forecasts from earlier chosen
actions, versus reversing one term. A sustained likelihood loss
resets just the offending lag. It does **not** install the
opposite command. No earlier command affects parameters via a
bill within the search window. A heuristic for binary outcomes,
not calibrated odds in an adaptive selection.

* P47, Pulse: require Alarm expected gains ≥1 over the two-lag
  account in each layout and law; late ≥61 strong, ≥57 weak.
  Test the alarm itself on the actual first 512 after rejection:
  weak score ≥50 on Flip, ≥4 better there than Margin, ≤.25
  sacrifice in Hold expected income. Check resets versus untouched
  lag and verify all original two-lag tapes.
* P48, Junction: require ≥2 expected gain per task/law over the
  matched original Reconciled. Check all of its original tapes.
  On each Carry task ≥10 complete tables, and ≥78% late free
  on Carry and Trick. Same estimator, no new information. If a
  fixed low rate is within .25 expected and two points of the
  critical weak/late tests, retain the simpler mechanism instead.
  If greed takes identical actions or does as well, prefer it.
* Report all results, including failures and the first Trick cost.
  Any gains are over used populations, not fresh transfer. The two
  studies are complementary diagnostics on a single freeze. Run
  `transfer.study risk checked` then `transfer.study stake checked`
  with 1,200 s each. No broad qualification or product change.

### P47 interruption · optional accounting error · 22:14 UTC

Attempt 65, [failed](results/risk-failed.json), 3.525 s wall,
17.699 CPU s. An undefined local was referenced only on nonempty
retirements, **after** the life in question. Tests with empty
logs missed it. 24 completed cells (98,304 saved actions) plus
unknown partial work. No study result. No scientific readout
before correction. Keep partial data; compare all 24 complete
row hashes against the full rerun. Refer directly to the world's
own second delay in this one diagnostic and add a nonempty
regression test. No policy or gate change. Same registration,
new output name `riskretry` to avoid mixing attempts. Save each
result before the next launch; the verified collector expects
the most recent run, not an older receipt.

### P47 · conserve expensive moves, reject the alarm · 22:17 UTC

[Completed repeat](results/riskretry.json), 192 lives, 786,432 paid
commands. 24 repeated in the action sample, distinct from the 24
complete rows from the interruption which also matched the full
rerun byte-for-byte after excluding only the run key. Every old
two-lag record matched, and unchanged Reconciled repeated all 32
of those complete tapes. The additional physical model did not
cause the gain here.

Expected | Apart Hold | Apart Flip | Mixed Hold | Mixed Flip
---|---:|---:|---:|---:
Original | 59.32 | 58.44 | 59.31 | 58.48
Greedy | 59.65 | 58.52 | 59.03 | 57.73
Frugal | 60.03 | 59.58 | 60.27 | 59.54
Margin | 60.63 | 59.72 | 60.95 | 59.95
Alarm | 60.54 | 59.70 | 60.70 | 60.07

The primary Alarm income and late checks pass. But its first
512 weak Flip scores 48.18 and 48.23, only +1.24/+2.34 vs Margin.
Alarm retired prices even when nothing changed: four and eight
times in Hold. Reject the alert. Margin alone gains 1.28–1.64
over the original and .14–.68 over Frugal, but still misreads an
early reversal (46.94/45.89), and Mixed Flip complete probes
6→4 out of eight. Greedy and a constant lower exploration rate
do not suffice here. Carry all prespecified controls to P48.

### P48 · the same pricing rule, less waste and a sharper mistake · 22:22 UTC

[Stake](results/stake.json): 320 lives, 1,310,720 paid steps,
20 repeated in the action sample. All 64 original Reconciled
tapes reproduced. Every one of 160 matched pairs passed the
pre-exception check.

Compared with its own fixed 1/8, Margin gains +2.90 [2.67,3.14]
and +2.68 [2.42,2.95] expected cents on Carry; +2.92 [2.68,3.16]
and +2.75 [2.49,3.02] on Trick, in Straight/Inverted order.
The fixed low rate gains 2.18–2.34, Greedy 1.31–1.87. The alarm
also clears the income and late checks (+2.58–2.70) but does not
improve lifetime means vs Margin. Retain **Margin**, not the
specialized reversal alarm. Cost .727 ms per command, very close
to Reconciled on the same rerun. These are used cases.

Margin Carry first 14+16 out of 32, complete 13+15. Trick first
2+0, complete 0. First eight free Trick purchases 53.91/42.19%,
late 91.41/91.34%. Frugal actually did better on late free
recovery at 93.17/91.77%; its weak direct scores lagged Margin.
Better prices make the bad first assumption more decisive too.
The previous 23/32 complete Carry result for Reconciled stands.
The action scheduling test does not re-establish the causal
conclusions for a new policy. Next, hold the original policy
fixed for a separate intervention on the exact physical rules.

## P49 · how much of a physical relation survives one contrary row?

An outside read-only assessment checked the actual P45 registration
and challenged the exact transition language. A relation supported
on 64 rows has about a 73% chance to get at least one contradiction
at an independent 2% error per use. Test the implication on the
actual windows, not that illustrative power calculation.

[Label edit](fault.py), all 32 exposed Carry histories, same paid
digest as P46. Use the last refit on exactly 128 transitions, same
prices, sensor and random draw. Change one training **target** for
G, chosen on the most recent row with open relay R. Not an actual
physical glitch: predictors, future states and billing history
remain frozen. As a sham change only the unrelated controllable
target D in that row. Use all eight first joint questions.

Compare the original exact inference to a [factored count](counted.py)
in the same representation. One relation per target. With a unit
prior on each outcome, admit at most 1/8 estimated dissent, prefer
a global winner to testing a switch, otherwise favor high support
and high agreement. Same fit window, command and pricing. Not a
test outside the shared signed-copy/product language. Expect loss
of ≥20/32 fully correct preferred-direction sets on one G error,
none on D. Expect the count rule to retain ≥24/32 on G error and
≥28/32 unmodified. Report commands separately. Only compare
new physical noise if the frozen challenge exposes a difference.
`transfer.fault`, cap 600 s.

### P49 · support, not unanimity · 22:25 UTC

[Exact frozen reruns](results/fault.json): 32 tapes × 4,096 paid
transitions. In **all 32** refits with one bad G target the original
method lost every preference on the eight new questions (256/256
correct preferred directions to 256/256 ties). Actual choices
224→128, 96 changed, full eight 24→0. The unrelated D error
changed none. Counting on the very same 128 rows retained every
preferred direction (256/256) and paid all the same 32 exploration
mistakes in each of the three treatments. This isolates a bad
training label. It does **not** show the same stability when the
world itself occasionally fails. Next test that difference.

P47–48. Verified private evidence: `graph-agent-transfer-evidence-23.zip`
(1,061,597 bytes), SHA-256
`94d0e93e744e3b7dfefc6d60a9ceb5fd89f37e97858c77d5a84111a55ed5e9cd`.
See [recovery](../docs/RECOVERY.md).

## P50 · does occasional physical failure erase transfer?

Small independent, open diagnostic requested by the outside review;
not a significance test. Keep the P45 controllers, prices, rules
and ordinary exploration unchanged. Compare the same Counted
frequency rule fixed in P49. [Spark](spark.py), two calendars per
bill order, both hidden orientations. Compare a working connection
and **2% chance to invert the relay-to-gate transition whenever
used**, starting at birth. Real paid lives now; all later
observations, learning, interventions and invoices are genuine.
Same external disturbance draws on both future laws. Keep both
Carry and the indistinguishable Trick.

Use the first common free opportunity under both noise conditions
after the hidden boundary. Before it the downstream gate is
independent of every earlier purchase. Require matched exogenous
draws and choices through the first possible noise observation.
Score the choice that improves the *chance* of opening the gate,
not whether it happened to open on a corrupted step.

Count full first Carry tables over eight histories (four calendars
twice), right choices, free transfer late, realized and expected
total income. Predict ≥2 fewer complete sets for Circuit on noise
than clean. Need Counted ≥2 more than Circuit on noise, no loss
of more than one on clean, and no expected loss >.5 cents per
task and law vs Circuit. Screen only. Ordinary exploration can
conceal a good quote; this time score the actual command anyway.
If the direct method also anticipates the unfamiliar combination,
look at interference or changed support before drawing a lesson.
`transfer.study spark checked`, cap 900 s.

### P50 · a real occasional fault is survivable · 22:28 UTC

[Spark](results/spark.json): 96 lives, 393,216 paid steps, 24
action repeats. 48 pairs in each comparison; 48 matched first
forks and 48 noise prefixes verified. Mean 16.25 relay failures
per noisy life before contact, 39 total. All figures are from
only **four calendars**, each used in both orientations.

| Carry | Full clean → noisy | First command | Late free |
|---|---:|---:|---:|
| Direct | 0→0 /8 | 5→5 /8 | 89.4→69.1% |
| Exact | 5→0 /8 | 6→5 /8 | 89.4→54.4% |
| Counts | 5→5 /8 | 6→6 /8 | 89.4→88.9% |

This clears the registered small screen. On noisy Carry the
expected income gain over Exact is only .122 and .117 cents per
step for the two orientations, ~0 otherwise. .253 vs .248 ms
per command. The **opposite** action on joint contact remains
hard: late noisy Trick only 50.24% vs Direct 68.97%, clean
50.61% vs 89.35%. Occasional misfire and systematic exception
are different problems. Next ask how much of the early success
came from prescribing the correct physical dictionary.

## P51 · an arbitrary rule inside the path

The original benefit could depend on having the exact little
language of signs, copies and one-sided switches built into the
transition search. Change the language of the **world**, not
just the port permutation. Keep P45's payment and exploration
rules fixed so the result need not be credited to P47's lower
spending. Do not supply the order, selectors, occupied switches
or affected indicator.

[Mosaic](mosaic.py): 12 anonymous binary inputs. Retain two
separate training contacts and the first joint free purchase.
Two additional bits are one-step copies of two fresh signs.
At an enabled relay they select the final gate response to the
intermediate indicator. **Mixed:** a random permutation of copy,
inverse, always open, always shut over the four selector settings.
**Plain:** the same copy or inverse everywhere. The previously
useful sign P should influence the buyer in only two of the four
selector settings in Mixed, and in none of the familiar switch
settings. The value of an open gate in two steps is still a
positive 13.5 cents in expectation over new signs. An open gate
can be purchased only when the two contacts work together; hence
no direct action evidence in the old histories. Trick again
violates just that composition.

[Fragments](fragments.py): count small observed combinations of
literal values on the current input and command. Infer a local
positive or negative conclusion about each next bit, leaving
incomplete or ambiguous predictions unknown. Screen by support
and agreement against a fair-coin reference, with a fee counting
searched hypotheses. Do not add a rule with a sufficient shorter
part. Explore context size up to four, 1,024 transitions, refit
every 128 purchases. Follow the outcomes of both commands through
predicted inputs as before. No product or switch templates in
this transition learner. Still strong assumptions: small useful
conjunctions, near-determinism, fully observed binary state,
repeated opportunities, two candidate bill terms in a restricted
dictionary. Search grows rapidly with width. The fee is **not**
a calibrated probability on biased data.

* Compare three literals (SmallMap), one-step lookahead with
  four literals (FlatMap), conditional association, Counted,
  and the same signed-count rule given 1,024 records on the same
  refresh schedule (DeepCounts). Eight calendars. Both impostor
  and lawful twins; no blanket score pooling those at entry.
* Principal outcome: all four useful combinations correct on
  the first joint Mixed fork **and** no flips from varying P
  where irrelevant across any fork. Also report the plain
  eight-way tables. Require ≥5/8 full Carry sets per task,
  ≥3 more in Mixed than each of FlatMap, signed counts and
  direct association, and ≤10% unnecessary P flips. A smaller
  order within one set vetoes need for four. Report paid choices
  on the physical first row only with an available denominator;
  no credit when the new connection is inactive by construction.
* Secondary: late free ≥70% in both future laws, direct-only
  ≥78%, no expected loss >.5 vs the direct rival. Do not call
  it practical if slow or if the result needs the particular
  clean grammar. If the new rule loses, separate missing local
  evidence from conflict during composition before expanding.
  `transfer.study mosaic checked`, cap 1,200 s.

### P51 · the apparent rule that blocked the real one · 22:32 UTC

[Mosaic](results/mosaic.json), 192 lives, 786,432 paid actions,
24 action repeats. All 96 paired prefixes and forks verified.
Primary gate **failed**. Zero unnecessary flips is not enough.
No method bought a full first Mixed table. All scored exactly
50% on the four relevant choices, 4/6 actual useful first
commands for Carry and 2/6 for Trick; two actual probes inactive.
Even on Plain Carry, Fragments achieved 0/8 full tables versus 6/8
for both signed counts. Do not claim zero-shot transfer.

| Mixed | Late Carry | Late Trick | ms / command |
|---|---:|---:|---:|
| Direct | 47.79% | 52.54% | .981 |
| Deep counts | 47.79% | 52.54% | .326 |
| Four literals, one transition | 47.79% | 52.54% | .657 |
| Three literals | 57.10% | 52.54% | .385 |
| Four literals, through the relay | 85.91% | 88.36% | .679 |

Late Mixed exceeds direct by +38.12 and +35.81 percentage points
but lifetime gains are only .063 and .061; Plain *loses* .062
and .056. Other single-command tests 86.8–87.7%.

The first transfer hits a demonstrable **conflict**. Count the
exogenous training rows only (0.129 CPU s). For each of 16 Carry
histories at the cut, take the 1,024 rows ending just before
`floor((cut−15)/128)×128+15`. There are 307–347 X-alone rows,
333–369 Y-alone, 331–367 neither. Every X=1 predicts R′=0;
every Y=1 predicts R′=1. Both singleton rules have zero errors,
far above the 25-bit threshold, neither can be removed by a
shorter part. At first joint contact the relay prediction MUST
be unknown. Not enough evidence is not the whole story. X alone
cannot explain R′ when X=0, whereas Y alone can explain both
signs. Test whether preferring rules that also explain the other
side can cure this, preserving genuine one-sided relations.
First settle a different open issue: do accurate physical
predictions justify a genuinely costly choice?

P50–51. Verified private evidence: `graph-agent-transfer-evidence-24.zip`
(611,312 bytes), SHA-256
`0b2aede769dd7f59bc118eb8d46db846259e3448d0f8cb6680d5ae89af8f1df3`.
See [recovery](../docs/RECOVERY.md).
