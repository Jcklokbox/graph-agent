# Which commands can share a consequence?

[Current record](README.md)

## P33 · can different paid actions count as the same event?

First, [count purchased evidence](pressure.py) on P32, not just
whether a paired world's coin could differ. Give an informed grader
the change point, valid marker and the two candidate rates. On each
actual good harvest without restoration, multiply likelihoods under
.95 and .45 for the actual meter. A direct grade separates them
exactly. No outcomes from another world. Ask where the cumulative
odds first reach 9:1 for the new price. This is a privileged reference,
**not** the agent's certainty or an independent statistical test.

For Hold on Release, none of these purchases in **4/48** cases.
In 39/48 the grader already had 9:1 within 32 visits; **12** of
those still earned less than 80 cents late. On Onset the grader
knew by 32 in **all 48** and 47 nonetheless finished below 55.
The median first restoration was at index 24 and first restored
harvest at 26.5. Stamp did no better there (47 low late). Hold
cited the right payment event throughout the last 64 and the
literal marker on 99.9% or more. Diagnostics on the exposed result,
0.82 CPU s, no new actor calls. A correct address is not enough.

Hypothesis: two different commands can enact the **same** best
purchase on opposite sides of a cue. Credit its effect on the next
visit in one role table, not four weakly populated transitions.
[Crown](crown.py) joins different current winners only when each has
a unique observed lead. All other commands keep their own identities.
When a map changes, reindex the last ≤128 real purchases. Keep the
old age invitation per physical action and cue. Keep the marker
selection and payment competition unchanged. Ordinal uses relative
rank for all commands. Held variants omit the second discount only
with the role address active. SingleCrown removes both predecessor
and forecast conditional on an active role. Count active use. No
knowledge of command names, change point, meter or target.

P32 calendars and weights unchanged; use Stamp and Hold as controls.
Primary Crown. Require ≥2 cents Onset post-phase improvement over
Stamp with positive paired lower endpoint, ≥52 late and ≥12 full
interventions there. Require no loss >2 cents vs Stamp on any post
phase, either first 32 after a switch, or unrelated shops; also
worse than Hold by at most 1.5 cents on Live. Need one cent on
Onset vs SingleCrown to argue for a role transition. No selecting
the best variant as primary after reading. This can only reject
or motivate a new contrast. A different prediction is that **the
same raw command**, not the same role, affects future availability;
require that control before endorsing any useful role mechanism.
`transfer.study crown checked`, 1,200 s cap.

### P33 · both changes improved, but static Live fails · 20:48 UTC

| Method | Live | Free | Onset | Release | Full sets on Onset, of 48 |
|---|---:|---:|---:|---:|---:|
| Stamp | 55.59 | 93.67 | 46.87 | 90.54 | 4 |
| Hold | 57.71 | 93.85 | 46.46 | 77.19 | 4 |
| Crown | 55.14 | 93.60 | 51.93 | 93.13 | 24 |
| Ordinal | 55.61 | 93.75 | 52.02 | 93.67 | 26 |
| CrownHold | 58.27 | 94.51 | 53.07 | 72.67 | 35 |
| OrdinalHold | 58.69 | 94.79 | 52.55 | 73.22 | 33 |
| SingleCrown | 42.17 | 93.46 | 42.38 | 94.24 | 3 |

Post-phase target price in cents. Crown improved Onset by **5.06
[4.54,5.59]** and Release by **2.60 [1.30,3.90]** vs Stamp. First
32: +0.85 and +7.75. Late Onset 54.67 vs 49.22. Gain over the
simpler SingleCrown +9.55 on Onset but −1.11 on Release. Yet **Live
lost 2.57 [1.85,3.29]** to Hold. Reject universal promotion. Holding
the role estimates made Release worse still. Do not choose another
ranking. Role use 100% on last 64 queries in all laws. Unrelated
shops unchanged vs Stamp, whole life 54.35 vs 54.27 expected,
54.28 vs 54.22 received. Not a broad gain.

384 overlapping histories matched over 1,065,024 steps. 1,344 lives,
84 repeats, 2,016 paired prefixes, 134.38 s wall / 800.95 CPU s.
Crown ~0.149 vs Stamp ~0.145 ms per paid tick, excluding scorer
probes but not bookkeeping. [Record](results/crown.json).

## P34 · identity or role?

[Stock](stock.py): a fresh purchase test of the *reason* for
sharing. Continue the two cue orders, delayed bills, command and
word permutations and three meters. No store, command, price or
timing labels. In Shared both harvests deplete one resource. In
Raw a different physical command gives the next harvest time to
ripen. Split starts Shared and switches to Raw halfway. Merge the
reverse. Each world played from birth. Paired sensory histories
must match until an actual bill changes. Count missed opportunities
to obtain information rather than throwing them out.

The informative situation: the last purchase was a harvest but
today's cue calls for the other one. In Shared restore, in Raw
collect. This is the stationary long-run choice under independent
equiprobable cues. Write d for the continuation value difference
between a restored and a harvested starting state. If the chance of
depletion is p = 1 or 1/2, d = p(95−25−d), so **35 or 23⅓**.
In either case 45 < 25+d < 95. A fourth command pays only 5
and cannot offer better readiness than restoration. No promise of
optimality at the finite horizon. Near the end, replay from before
the first cue with all four pairs of earlier/later signals, at the
first opportunity after each physical predecessor in the last 32
visits. Require both earlier harvest states and the restored state
in a full set. Report absences as misses. The `switched` probe
asks only about the informative other harvest, after **each** of the
two possible previous harvests.

Same weights as Rotation, 24 calendars × two tasks per law. Compare
Crown to Stamp without selecting from fresh outcomes. Keep both
held variants and SingleCrown. Predict that collapsing the two main
commands masks their different effects on the next visit: Crown
loses ≥5 cents in post-Raw and Split against Stamp and misses ≥8
more switched probes on each. On Shared or Merge a positive effect
of ≥1 cent in the reverse direction would show a genuine tension.
Check opposite cues explicitly, not only average earnings. No
qualification if losses exceed two cents vs Stamp on any post
phase or either early switch. Reject another compression if the
failure is in the cue, missing interventions, or a cheap one-step
table already ties. `transfer.study stock checked`, cap 1,200 s.

### P34 · real distinction lost, smaller economic effect · 20:52 UTC

Each cell: **post-phase target cents / complete probes of 48**.

| Method | Shared | Raw | Split | Merge |
|---|---|---|---|---|
| Stamp | 55.85 / 23 | 69.38 / 11 | 67.82 / 12 | 51.81 / 0 |
| Hold | 58.51 / 37 | 70.31 / 23 | 64.76 / 13 | 53.72 / 1 |
| Crown | 54.99 / 13 | 65.16 / 0 | 65.28 / 0 | 52.47 / 13 |
| CrownHold | 58.27 / 45 | 65.59 / 0 | 63.15 / 0 | 54.98 / 33 |
| SingleCrown | 42.31 / 0 | 66.32 / 0 | 66.22 / 0 | 42.33 / 0 |

Crown vs Stamp **−4.22 [−4.92,−3.53]** on Raw, **−2.54
[−3.25,−1.83]** on Split; opposite-harvest probes 33 and 36 vs
48 and 48. In actual play when encountering the opposite demand
late, 82.06% and 82.70% correct vs 99.84% and 99.61%. Full-state
coverage 47/48 and 48/48, correct cue and role in use 100% late.
The price losses were **smaller** than the five-cent prediction
but larger than the limit of two. Reverse benefit on Merge only
+0.66 [0.09,1.22], despite 17 vs zero switched probes there.
SingleCrown beat Crown on Raw and Split income. Do not collapse
commands globally. The held role table wins some difficult probes
yet had **20/48** Split cases with no distinguishing bill.

[Stock](results/stock.json), 960 lives, 2,674,560 paid steps, 60
repeats, 1,440 common prefixes. 128.26 s wall, 764.03 CPU s.
Preserve physical identity as a competitor and test evidence-dependent
sharing later. First see if the actual cross-address result survives
in one policy with real route behavior, not a separate notebook.
