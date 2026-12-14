# Sharing experience, not task labels

**14 December 2026 · optional policy `4d29372`.** One frozen controller
passed all three behavioural screens on new calendars. It tries a
promising action sooner and can return to separate choices later.
It still pays for too many checks. **Keep the default unchanged.**

| Decision | Night → Context |
|:--|--:|
| Wait for one winner to suit both cues | 9.06 → 6.15 missed visits |
| Wait for a former difference to return | 22.88 → 10.68 |
| Earn across 22 services | 57.013 → 57.139 per 100 steps |

The same code **without** cross-cue offers earns 57.166 there, but
waits 13.43 visits on the first task. See [the controls](#which-part-pays)
before attributing any gain, and [what could fail next](#limits-and-next-decision).

Try it first, from this checkout with Python 3.11:

```sh
PYTHONPATH=development python -B -S -m context 3 --detail
```

In this *practice* life, command 1 used to lose under both cues.
At encounter 193 it pays 1 instead of ⅓ under one cue. At the next
opportunity under the other (197), the learner spends an action on 1.
Both possible continuations make that same check. If it pays 1 too,
the learner chooses it on 11 of the 12 chances starting there. If
it pays ⅓ it does not choose it on the next eleven. In a steady twin
it never tries 1 in that window. An oldest-first bonus also picks 1
at 197, so this is not a discriminating test. Compare practice 0.

## How decisions work

[Route](../development/graph_agent/routes.py) •
[how a bill is priced](../development/graph_agent/_bills.py) •
[installed CLI](../README.md#experimental-memory-on-a-route)

- Binary readings and one real payment per action. No task, phase,
  cue index or best-command label. Returning within 32 steps closes
  a trip. A ledger learns where each choice tends to lead and prices
  different payment times. A previous marker can split a quote only
  by beating pooled, passive and sensory explanations before payment.
- Surprising bills can displace old estimates. A stale, below-average
  quote can borrow the pooled price. A winner elsewhere can nominate
  a check, never book a local success. Its squared incentive debits
  competing squared age bonuses when present. No clock is reset.
- Learned destinations share the resolution of graded payments,
  separately for entering and leaving. Their prices stay separate;
  each retains at least its own estimated dispersion.
- These are heuristics, not an exact Bayesian model. Memory can grow
  quadratically in distinct readings. Only the installed package
  decides; `context/` contains controls, worlds and checks.

## Fresh comparisons

New schedules in familiar generators, **not** new domains. Income
per 100 paid steps. Ranges: matched mean differences ± two estimated
standard errors across calendars, no simultaneous coverage claim.
[Notebook](table.py) learns prices, earlier events and when to
check again. It has no map. It uses more than the historical
TwoStep design; do not confuse the two. Counts measure fixed checks,
not percent of an intelligence project achieved.

### 1 · Silent change: 6/6

96 calendars. A context that used to require B now rewards A too,
or instead rewards a third command C. Wait counts missed chances
until the first purchase on that cue, including censored lives.
The other cue is unchanged. Each income pairs the relevant change
with its unchanged twin. “Common” means a common best command,
not equal reward distributions or irreversible merging of memories.

| Agent | Common wait ↓ | Use after change | Third wait ↓ | Other skill if C wins |
|:--|--:|--:|--:|--:|
| Context | 6.15 | 78.8% | 14.56 | 84.0% |
| Supported (night) | 9.06 | 60.2% | 15.27 | 84.9% |
| Linked | 1.97 | 85.9% | 4.82 | 31.4% |
| Notebook | 7.00 | 73.3% | 14.06 | 80.9% |
| No outside offers | 13.43 | 59.2% | 14.16 | 88.2% |

Versus Supported: common wait −2.92 [−4.53,−1.31]. Mean loss in
later affected visits after checking falls from 1.80 to .57 units
per life. Protected skill −.91 points [−3.33,+1.52], within the
five-point margin. Not as fast as Linked: the changed-tail income
difference there, +.005 [−.123,+.134], is a tolerance pass only.

### 2 · Recovery and inversion: 6/6

40 calendars. Same life through A/B → A/A → A/B, B/A or A/A;
a fourth twin remains A/B. Require ≥8 correct in the last 12
encounters for **each** cue and phase, in **all** branches.
Complete sets: Context 40/40, Supported 39/40, Notebook 37/40,
isolation 40/40. Return wait 22.88 → 10.68 (−12.20 [−16.88,−7.52]);
inverted wait 12.82 → 12.13 (−.70 [−4.69,+3.29], unresolved).
40/40 vs 39/40 differs on just one calendar, not a proven advantage.

### When a trip pays: 5/5

16 calendars × 18 twins. The alternative improves from .15 to .95
against .85. Use after the hidden change rises from 1.2% to 83.9%
on entry and 1.6% to 83.2% on exit (Supported → Context). Separating
calibration gives 9.4% and 35.4%. A simple accumulator reaches 87.7%
on both but chooses an inferior noisy option on 26.4% of steady
visits vs 7.1/7.9%. **Immediate** noisy bills remain a failure:
44.6% steady, 45.1% after one flash. No dedicated gate covered those.

First exposed exit example, calendar 0: a hidden rise at visit 121
was not checked until 165. On the next 12 trips the agent chose the
alternative 12 times after lasting improvement, twice after one flash
and never when nothing changed. Recalculating that *first recheck*
on the same memory: separate meters would skip it; turning off
the map alone would **not**. See the saved route example in the archive.

### 3 · One policy across 22 services: 13/13

60 new matched bundles. Original, town and cue groups get equal
weight, with equal subgroups in town. Use *one* controller design
throughout; each separate game starts a new life. Some services
alternate two counters inside one life. The books relay gets the
service label to choose specialist tables. Multiplying the gate
counts would be meaningless; the schedules and questions overlap.

| Controller | Pay | Context minus this controller |
|:--|--:|--:|
| Context | 57.139 | |
| Crossing | 57.078 | +.0605 [+.0004,+.1206] |
| Supported · 11/13 | 57.013 | +.126 [+.065,+.186] |
| Linked | 56.594 | +.545 [+.500,+.590] |
| Revisit | 56.060 | +1.079 [+1.010,+1.148] |
| Books relay | 56.195 | +.944 [+.855,+1.033] |

After the hidden change, the two missed contrasts vs Linked and
Crossing move from −.006 / −.093 (Supported) to +.246 [+.124,+.368]
and +.159 [+.047,+.272]. This is pooled: on reed the changed margin
vs Linked is still −.110. Against Supported, 18 task means
higher, 3 lower, 1 equal; only 9 higher and 2 lower by two SE individually.
Remove the two best contributors named from old data (return and pair):
+.081 [+.030,+.132] remains.
The market still loses −.390 [−.698,−.083]. Mean prices there show
+.197 at the changing shop, **−.613** at the steady cue nearby.

### Are the extra parts necessary?

Reprice the same 60 bundles, add three simpler learners (3,288,396
paid steps) and a second *privileged* table relay. This is a paired
deletion test, **not** a fresh replication.

| Alternative | Gates | Pay | Context minus alternative |
|:--|--:|--:|--:|
| No outside offers | 13/13 | 57.166 | −.027 [−.043,−.011] |
| No debit to other checks | 13/13 | 57.139 | +.0002 [−.0053,+.0057] |
| Notebook, no labels | 4/13 | 53.795 | +3.343 [3.180,3.507] |
| Books with Notebook for cue tasks | 7/13 | 56.365 | +.774 [+.689,+.858] |

The 22-task panel does **not** require the sharing rule. Removing
it even helps slightly overall, at the price of waiting 13.43
rather than 6.15 chances for a common winner on the first screen.
An agent that always shares and one that never does both miss
something important.

Removing the withdrawal from competitors (**Single**) still met
6/6, 6/6 and 13/13 on these exposed substitutions. So did two
other variants on the *first two* questions: no payment renewal
and the earlier Gate, not tried on these final transfer schedules.
That does not undo Gate's miss on its own registered draw.
On timing, Single also got 5/5 with the exact same 665,262 steps:
of 66,093 marked quotes **none** would have debited a competitor.
The screens do not establish a need for the debit. Drop it from
the next baseline before testing more additions.

In a direct comparison, removing both destination readouts drops the
score from 13/13 to 9/13. It costs .321 [.250,.391] overall, 1.288
[.927,1.649] on routes and 1.668 [1.216,2.121] in mixed lives.
In the original group it **saves** .087 [.036,.139]. Counts and
rules for timing bills still use motion; this comparison is not
“a graph vs no graph”.

A **Trip** link associates a departure with a reading before the
return, possibly the very next reading. Immediate means the ordinary
one-step motion quote plus a separate arrival override. Turning
either off does not remove all transition data.

| Readout retained | Gates | Pay | Full minus this policy |
|:--|--:|--:|--:|
| Immediate only | 9/13 | 56.806 | +.333 [+.275,+.390] |
| Trip map only | 13/13 | 57.155 | −.016 [−.047,+.014] |
| Neither | 9/13 | 56.818 | +.321 [+.250,+.391] |

Keeping the trip map but dropping the immediate readout still
meets all thirteen. Keeping only immediate destination pricing
loses 1.203 [.911,1.495] on routes and 1.658 [1.235,2.082] in
mixed lives. This supports the trip valuation on these tasks,
not a claim of multi-step planning or full generality.

### Which part pays?

Oldest reallocates invitations by local age. Debits can still leak
direction. Against this partial control, Context checks 2.83 chances
earlier and earns +.202 in the common changed tail. If C wins, it
waits **4.09 longer** and earns −.196. Protection vs the previous
Gate controller: +1.93 points [+1.14,+2.72], short of the +2 target;
versus the same controller without withdrawals, only +.73 points.

| Lifetime advantage | Common | Third | Recovery |
|:--|--:|--:|--:|
| vs Supported | +.246 | +.172 | +.126 |
| vs Notebook | +.321 | +.325 | +.094 |
| vs removing outside offers | +.023 | −.139 | −.078 |

Only the **last row** attributes gains to the offers. Its common
range is [−.012,+.058]; third and recovery are clearly negative.
On the unchanged twin alone, offers cost .120 [.088,.152].
A win against an older agent need not pay for the new mechanism.

A second 2×2 comparison on the same exposed calendars also removes
the new memory update. Averaging the two orders of adding offers
back, they save 7.36 common chances, but move lifetime income just
+.003 / −.131 / −.106. With **both** changes removed, gains over
Supported are still +.233 / +.333 / +.168. Those are not by themselves
evidence for the usefulness of a graph.

On the same exposed calendars, change **only** the old fallback.
Instead of using a pooled forecast even when it is below neutral,
use the higher of neutral and the old local estimate. Supported
then waits 9.83 instead of 22.88 on return, but 13.03 instead of
9.06 on initial sharing. This single substitution explains much
of the recovery speed, not the income or both speeds together.

### A *new* discovery: direction 4/4, value 1/3

Two outsiders start equally bad on both cues. After a hidden
date either outsider or neither can improve on each cue: nine twins.
When one outsider first pays differently on one side, was it
tested before its rival within twelve visits on the other?

| Method | After the news | Matched steady twin |
|:--|--:|--:|
| Context | 89 | 43 |
| No outside offers | 45 | 43 |
| Age-directed offers | 66 | 55 |
| Supported | 90 | 10 |
| Notebook | 92 | 20 |

Out of 96 cases (48 paired calendars × 2 outsiders), missing counts
as zero. Each policy has its own discovery time. One short window for
Context. Selectivity (right minus decoy, less the steady difference)
rises 71.9 points; target checks come 7.29 chances sooner. **Notebook
also responds.**

Versus removal after a common change +.160 [−.039,+.359], one side
only −.277, different outsiders −.442. Other skill −4.44 points.
Only that last measure passes. Lifetime −.128 [−.187,−.069].
Even perfect agreement at the same marginal rates gives −.004
[−.069,+.061] for the full life.

### Limits and next decision

Raising passive payments by .30 on the same recovery calendars
cost .268 [.203,.333] after subtracting the extra payments. Only
34/40 sets remained complete. Replacing just the running threshold
by .5 recovered .010 of .309 on four exposed schedules: not enough.
A separate market repair looked promising (+.253 in expected pay),
then failed on 12 mixed bundles (−.433 after a change on travel,
−.007 overall). Neither change ships.

The most promising open variant shared a win **once** when a
previous loser took the lead. On all 48 *opened* discovery
calendars it recovered +.155 versus standing offers and +.027
[+.018,+.036] versus none, but just +.007 vs redirecting the same
notice by age (interval includes zero). It failed its next veto.
If the winner elsewhere was already known, no event need occur.
On 24 opened silent calendars: wait 16.67, tied with isolation,
vs 6.42 for Context. This variant does not ship.

Why not insist on 1.30 chances? Before a paid check, two twins
can be observationally identical. On these 96 schedules, with an
onset **uniform over eligible opportunities** after the first 12,
even knowing the winning rival and cue order in advance costs at
least 27.45 probes on steady twins per 100 eligible chances
to reach that wait. Context spends 13.42 at wait 5.85 under that law. The
actual study draws near mid-life, where the analogous bound is
8.46 per 100 after the window opens. This scheduling bound is not
a universal limit or the actual controller's observed wait.

**Next experiment, not started.** Can a learner distinguish which
rival is worth its **next already-budgeted check** from whether it
should spend **another check at all**? Start without the debit.
Compare moving a paid check, adding one, and leaving it alone.
Price the first disagreement on
opened shared / third / one-sided / unchanged twins, then replay
their continuations. Compare lifetime income to isolation and wait
to Context. A notice and an old winner need not imply the same thing.
Stop at 30 minutes or earlier if no decisions differ, common wait
loses >2 chances, any protected skill loses >5 points, or the
mean lifetime gain over isolation is not positive. No new holdout until
a discriminating comparison survives.

## Scope and recovery

- Exposed Field Panel 1.0, *not fresh*: 68.12/100, 6/7 skills,
  still misses resource preservation. v60 51.64, main 54.85,
  TwoStep 64.38, Supported 68.13, Revisit 68.19. No clear gain over
  the last two. Four-module closure: 1,246 lines and 86 ifs/conditional
  expressions vs 1,359 and 106 for Supported, not a hack score.
- Opened ~06:22 UTC. First veto 06:39–06:40: an incentive alone
  did not fix post-purchase failures. Meter missed speed, Peer lost
  selectivity; Gate missed a protected response. No earlier result
  replaces the frozen decision. History: `git show a502086:context/README.md`.
- Across the 22 services, worker CPU including simulation: 1.51 ms
  per paid step vs 1.36 for Supported. On the first two screens,
  sharing identical prefixes matched all 112 sampled receipts.
  For 32 paired repeats: 245 → 175 wall seconds, not faster inference.
- Local installed wheel: all three CLI routes worked. 55 focused
  tests passed. The installed policy also reproduced five archived
  treatments, 85,161 paid steps, including every choice and price.
  No T4 claim or exhaustive legacy validation.
- In the evidence package run `python CHECK.py --summary` for figures,
  `python CHECK.py all --mode verify --jobs 4` to reprice all receipts.
  `--mode sample` also regrows designated histories; `--mode repeat`
  regrows every registered decision. Readout and notice comparisons
  are secondary; see `open/readouts.py`, `open/notice.py` and the
  separate lab notes in the evidence edition. All keys are spent.
