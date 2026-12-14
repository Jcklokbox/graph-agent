# Night study · why return to a good-enough choice?

[Decision and limits](#decision) · [Second protocol](COMPETITION.md) · [First protocol](PROTOCOL.md)

Base `b1ae2f5` (includes the previous five studies at `1f2ba39`).
Opened 2026-12-13 21:58:26 UTC. No edits to the installed agent,
no change to the Field Panel 1.0, no historical gates.

**Behavioral contract.** An option was worse. It could now be
better. Make the cost of checking it back in real rewards while
the incumbent never deteriorates. Keep the existing delayed and
event-conditioned abilities and do not pay serious rent when nothing
changes. Beat both the best prototype by previous overall payout
(Renew) and a strong simple notebook on fresh lives. Equal actions,
observations, real payoff and time budget within each pair. A probe
uses a real choice, not an auxiliary query.

**What cannot be done.** Before acting on the alternative, histories
in which it has silently changed and stayed the same can be identical
in every observable respect. No policy can check *only* after a hidden
change. The question is whether its timing and use of evidence pay for
the opportunity cost, including negative controls. Check the identity
of the paired histories until observation changes. Do not select only
runs where the actor acquired the original preference.

## First decision, before pilot results

Is there even an advantage over a notebook in a local stationary-looking
scene? Do not build an integrated actor if an alternative rule cannot
clear this cheap screen. Old trace: in the exposed field panel's hidden
improvement case Renew chose the new winner on 43.9% of post-change
opportunities, discounted Thompson on 75.5%; unchanged twin 86.5% and
79.8% respectively chose the incumbent. We cannot infer the return of
a new policy from these traces.

Try the return of a **stoppable sequence**, not just the next outcome.
If the latent rate is p, a block of at most H tests stopped after the
first failure has expected length L(p) = 1 + p + ... + p^(H-1).
Its expected reward per unit of expected time is E[pL(p)]/E[L(p)].
This prices the right to continue after success, with no free
observations or absolute clock in the score. More uncertain rates can
have better upside than a low but well known rate. At zero success
probability, the sequence never gets that upside. This is a conservative
index relative to an optimal stopping policy, not the optimal control
law in a changing world. Start with the same drifting posterior
family as Renew; use .01 renewal / H=32 as a prior proposal.

Match a simple discounted Thompson notebook (.95 per local visit)
and a regularly checking finite-window notebook with a short follow-up
after a successful check. Include the same posterior without the
option value. Primary exploratory screen: average **earned lifetime
reward** in equally weighted changed/unchanged pairs, matched by life.
Use variable early/middle change dates and rate contrasts, report
both arms of the tradeoff. If this index loses to the strongest
simple solution or buys a mean gain with >1 reward lost per 100
in unchanged scenes versus that notebook, do **not** make it the
primary integrated approach. If evidence is small against either
simple solution, try a distinct hypothesis, not a series of full
life reruns tuning the same rule. Pilot evidence can direct research,
not qualify a release. Freeze a new evaluation before any qualification
and make previous behaviors an explicit guard.

## 22:00:30 UTC · first discriminator (2m04s from start)

`python -m revisit.pilot`, implementation `3003eeb`, CPython 3.11.18,
256 exposed tape pairs (128, 192 or 256 steps). The switch falls
between one quarter and two thirds; incumbent .48–.78, alternative
.10 to incumbent−.10 then either unchanged or incumbent+.08 to .985.

| Exploratory local learner | Both /100 | Steady | Improved | Improved arm use after switch | Delay, censored at end |
|---|---:|---:|---:|---:|---:|
| Discount .95 | 63.286 | 57.809 | 68.764 | 67.9% | 6.5 |
| Periodic 12, window 8 | 63.272 | 57.853 | 68.690 | 67.4% | 5.4 |
| Stoppable | 64.985 | 59.848 | 70.122 | 70.3% | 15.9 |
| Same model, average only | 62.631 | 60.302 | 64.960 | 29.0% | 67.7 |

Stoppable beat both simple controls here, by +1.70 (paired SE .14)
and +1.71 (SE .16) rewards per 100. This is **not faster first
checking**; the right to stop favors fewer attempts and a sustained
switch. The proposed local rule survives the first check. Before
building around it, challenge it with a much stronger notebook. Set
its design on these already-exposed pilots only. Include discount,
a periodic trigger and an age bonus; use the highest single average
per family (not per life) as fixed controls for later measurements.
The gap to a tuned notebook matters more than a gap to a stochastic
coin. A promising small rule must still integrate with memory.

The workspace was rolled back at 22:02 UTC during baseline selection.
Local commits f26e87c, 3003eeb and 27ef25e were lost. This restores
their experiment and decision record **after** observing the pilot.
The initial controls sweep was interrupted before its output was read.
All pilot outcomes below are development data.

## 22:10:09 UTC · nominal win rejected by stronger control

`python -m revisit.notebooks`, code 566eb98. Best of 56 alternatives
on the same 256 exposed pairs, selected by whole-life reward, one
setting for all lives. All controls see only the actual reward.

| Family | Selected setting | Both /100 | Steady | Improved |
|---|---|---:|---:|---:|
| Periodically check, continue on a win | period 36, recent 8 | 64.422 | 59.835 | 69.009 |
| Discounted Thompson | keep .985 | 63.945 | 59.621 | 68.268 |
| Discounted mean + bonus for time since last use | keep .95, .04√age | **65.037** | 59.976 | 70.099 |

**Reject** the original block as the primary integrated approach.
A simple discounted counter with an age bonus matches its reward.
When the established option pays above .68, its mean delay to first
trial is 17.7 vs 25.6 visits for the proposed rule. On these pilot
tapes it achieves essentially the same expected loss after a hidden
improvement (4.57 per 100 over the whole life). It does not pay more
when nothing changes.

Next decision: separate deciding *when to go back* from whether to
*keep paying for information*. A probe can be rational as a bounded
diagnostic series with the option of using its result later. Try
(a) expected loss from waiting versus rule-of-thumb check cost,
(b) the index of a two or three step adaptive test followed by an
explicit option to keep or leave, and (c) a small notebook retaining
long-term accuracy except on a surprising run. Keep the bonus counter
as the default simple foil. In addition to an isolated scene, a
useful controller must not duplicate a full exploration budget when
an irrelevant sensor varies; it must still split observations when
the difference actually predicts the reward. A cheap falsifier is a
same-bit-vs-new-bit pair with identical habits and a steady twin.

## 22:19 UTC · new direction, not another local index

The same pilot rejected a series of replacements: delayed opportunity
cost (64.35), a three-observation adaptive stoppable trial (64.94),
a surprise-triggered restart (64.02), and a clock carrying likelihood
ratios across interventions (65.03, vs 65.04 for the age bonus).
Keep a more demanding control too. Only thinning an **ignored** row
quickly, not one still accumulating evidence, gave 65.25, 60.35 steady,
70.16 improved (difference to age bonus +0.22, paired SE 0.12). This
is a small, exposed difference, not a basis for a win. Call it Focused:
retain .95 of missed evidence, cap active history by multiplying old
evidence by min(1,32/(1+n)) before adding the new outcome, .04√age.

**Pivot.** The next live question is which experience the clock
belongs to. A flash that did not affect the price should not restart
the search. Conversely, if it indicated a different opportunity before,
activity there does not count as checking here. Is the correct answer
already available from a *simple* abstraction? Challenge exact histories
with two notebooks: (1) trust whichever predicts better, all observations
together or exact frames; (2) also admit each individual bit as a key.
Score all rival predictions on the same real actions; no free pulls.
No context model receives a task name or an experiment clock.

Cheapest refutation, new but open development tapes: same frame,
random irrelevant lights, one informative light among them, dependence
on a conjunction, and dependence on an earlier light across a gap.
The formerly worse action can improve without any change in the other,
or neither changes. A controller needs at least +0.5 reward per 100
real steps across this menu versus the strongest single simple notebook,
without sacrificing more than 1 in the plain unchanged case, before a
larger validation. If the simplest abstraction suffices on the earlier
scenes, retain it as rival even if that shrinks the apparent advance.
Separately measure whether remembering an earlier light costs more
than it earns, including every intervening step. Do not equate solving
a cue with solving hidden change in a constant frame. Only a fixed,
fresh protocol may qualify the result.

## 22:27 UTC · a second apparent win fails its guard

Open menu, 48 pairs per scene. A mixture of the 8 current sensor
projections and 12 earlier-event keys, each using Focused updates,
earned **60.25** against **59.41** for Pick with 5 notebooks
(plain 64.56 vs 64.45, irrelevant lights 63.56 vs 63.62, one useful
light 60.98 vs 61.04, joint signal 58.31 vs 56.53, earlier cue
53.82 vs 51.39). In the unchanging plain scene 59.39 vs 59.10.
But across the whole menu improvement was mostly from doing less
damage when stable. The gain on improved lives alone was only .12/100.
Do not declare success by the total.

Exposed **mixed** guard: run the existing
`eval.scripts.effect_refresh.run` on all 12 old tapes with this
new actor. 53.29 overall versus 57.94 for Renew, despite 68.44%
instead of 31.94% use of the newly good option. The predictive vote
of an earlier cue was being charged against unrelated jobs. Delayed
answer accuracy 58.31% instead of 84.32%. Even without the earlier
cue model, exact Focused had 52.90 and switched 82.20%.
**Reject one lifetime evidence weight per representation.**

Next: keep losses local to a decision's context. Test the simplest
alternative to explicit event-by-action tables: when the cue changes,
does the direction of the reward difference reverse? Keep a one-number
contrast on each observed pairing and demand that it pay for the
symmetry assumption on actual decisions. Score only the chosen arm.
Add a hypothesis for a real effect on the next visit only if it can
earn its place. Compare against deleting it. Retirement checks on
this exposed mixed history: whole life above 58.8 (also above the
old 58.30 of Outcome), delayed answers at least 81%, changed-option
use at least 60%, no passing off improved static recall for improved
rechecking. Retain the five-scene guard. Independent lives and more
than the old exposure are still necessary.

## 22:42 UTC · a compact candidate earns independent testing

`8927792` reproduces the selected scratch model at the same precision
in both entry points. 60.38 vs Pick 59.41 on the first 48 open
pairs per scene; 59.90 vs 59.28 on the next 80. The second difference
is +1.18 steady but only +.06 when improved. Compare against a stronger
reading-aware notebook too; RecallPad selects one of 17 cheap keys
by predictive loss within the observed frame. It has access to the
same last-event bits. On the extension it scores 58.45 overall, but
beats our current actor 54.14 to 53.27 on earlier-cue lives. There
is no licence to claim per-scene dominance.

Mixed guard, 12 exposed lives: 58.85 vs 57.94 for Renew, old-option
use at the steady location 92.58% vs 91.32%, new-option use at the
improved location 67.12% vs 31.94%, delayed cue 86.38% vs 84.32%.
Here recall of a cue matters only where the response to it is paid.
One simple noisy orientation hypothesis is scored against ordinary
rates; no fabricated reward enters a table. Initial weights of recall
and previous-action hypotheses .02 per class beat the more intrusive
.125 in the development menu, though .125 did better on the old mix
(59.11). A clock in physical time instead of local opportunities
made more visits to the improved site, but doubled unnecessary checks
when stable. Drop it. Do not tune on the old panel.

One missing check: does the actor spend its trials where the price
is lower, or merely return periodically? Vary the earlier payoff of
the ignored option with an observable condition (sometimes a past
event). Hold the incumbent exactly constant. The change may affect
both costs, the cheap one only, or the expensive one only. Report the
risk of probing cheap conditions to the exclusion of expensive ones.
Run this open test before freezing a qualification.

## 22:47 UTC · the clock can be attached to the wrong opportunity

In the open price menu, 24 pairs per type, the actor earned 60.35
against Pick 59.78. But **deleting** recall, return effects and
motion got 60.43. When a *past* signal applied to only one action,
improvement minus null use was just 4.4 pp (RecallPad 18.4). In 48
pairs, duplicating conditional rows for each action increased this
contrast from 4.15 to 22–26 pp. That came at a cost on unrelated jobs:
60.08 to 59.40 on the short menu. Reducing the initial mass recovered
that loss but did not make a clear general gain. Do not retain a pile
of extra rows for this alone. A two-arm information/regret rule on
the plain pilot also failed to beat the age-aware Focused notebook.

**Decision before observation.** A neglected action may be a neglected
*sequence*. When resting makes the next visit rich and taking twice
is unproductive, an agent can learn to alternate. It will never notice
if the cost of consecutive use goes away without affecting its normal
path. An action clock says both choices were just tried. The relevant
check is the *missing transition*. Try paying for checks according
to the memory that the agent itself finds predictive.

Open paired releases: 160 visits. The formerly poor choice after
taking either remains poor or becomes as good as after rest. Rest
itself and the established rich opportunity never deteriorate. A
third ("flat") test changes both levels and is reported separately.
Intervening unrelated jobs count. Opposite action encodings and
random rates; only empirical evidence can support memory. The first
paid check must be the same in unchanged/released worlds. Before
retaining a more complex clock, require +0.5 earned/100 in hold/release
pairs over the old integrated actor, no loss exceeding 1/100 on hold
or on the ordinary five-scene menu, and no loss of the mixed guard.
If the old actor never acquires the initial habit, improve acquisition
first, not the measured release time by itself.

## 22:55 UTC · checking a transition, not just an action

Earlier integrated actor (8927792): 54.12 over hold/release, 50.65 hold,
57.59 release, 60.0% initial alternation. It often had no habit to
interrupt. A repeatable insight: compare the previous-choice hypothesis
to the ordinary prediction, not a naive .5. Back off to that prediction
with strength two and charge the hypothesis only for predictive evidence
above its starting odds. Keep the forecast update distinct from its vote.
A neglected *transition* loses certainty; the observed arm alone gains
an outcome. Do not count ordinary uses in another state as checks.

64 open pairs: **57.26**, 52.36 hold, 62.17 release, 75.6% acquisition.
On the unchanged twin it alternates 83.0%; with release it takes 86.7%.
Keeping conditional evidence forever instead of thinning missed evidence
gave 55.69 overall, 72.4% take after release and 41.1 visits to a paid
repeat instead of 17.8. The clock costs 0.94/100 in post-hold expected
payout versus *this ablation*; it is not free. Adding a second bonus for
future opportunities did not earn its keep. Mixed 59.20, use of improved
option 73.11%, delayed answer 86.85%. Five-scene 60.35 versus 60.38 for
the first integrated actor. No qualification results yet.

A stronger specialized **Transitions** notebook scored **58.46** here:
use it as a rival. It tracks just the previous local action and solves
two discounted state values (.75 chosen over .95 and one-step in open
trials). It failed the mixed guard (51.81). Do not conclude that the
integrated agent beats specialized alternatives everywhere.

**Next discriminator.** Can a learner pay to check when it sacrifices
less, and use that information elsewhere? The established option can be
predictably better in one condition than another, but *never changes*
in either condition. The challenger initially pays the same in both.
Its improvement may generalize or stay local. Randomize cost indicators
and compare to simple notebooks learning a *different key per action*.
A new mechanism must improve this exposed menu by at least .5 per 100
over the current candidate without losing >.5 on the five-scene menu or
breaking the mixed guard. Report whether it concentrates checks in
cheap opportunities *before* any change as well as after an improvement.
Do not infer that a better total alone means better checks.

## 23:04 UTC · stop on pricing and move to independent evidence

Open price transfer, 24 pairs each in four variants. Joint views 68.05;
separate projections per arm 68.18; posterior averaging of the two 68.30.
The simple five-key selector nearly matched us (68.03). Before any
change the cheaper windows attracted 16.99 extra checks per 100 visits
for the candidate and 19.24 for a simple two-key-per-option selector.
**Reject** the extra projection layer. Carrying the neglect premium
through a successful check did not help the plain pilot either
(65.22 vs 65.25). Stop trying to maximize that exposed menu.

Freeze the conditional-devaluation candidate f1fad60 (only explanatory
fields changed since) against all the old contenders and the strongest
simple controls. The separate practice population is for testing the
evaluator only. Tried sharing old policies' common prefixes with a
private state clone: just 9–17% faster on the timing examples. Reject
this optimization in favor of independently running both histories
and verifying their common prefix afterwards.

## 23:09 UTC · investigate a separate boundary, not the held-out scores

Revisit 1.0 is running from the frozen source lock in fa65ade. No new
actor may be substituted into that test. On the *old exposed* panel
the candidate earned 68.29, 6/7. But resource acquisition dropped from
73.4% to 45.3%. The released option improved; the earlier habit did not.
Sensor/action recoding preserved all decisions under coupled fair ties
in 96 representations of each of nine practice histories. This checks
name dependence, not general intelligence.

Next cheap falsifier on separate open tapes: when each action has a
different consequence depending on the previous local action, there
are three long-run choices: repeat either action, or alternate. Is the
problem learning the matrix, measuring neglect, or planning a path to
the neglected edge? In one regime a single check cannot possibly show a
change: only taking twice pays differently. Test this challenge without
dropping the price of getting there. Include the old transition notebook
and negative controls in which the current behavior remains optimal.
Only pursue a new method if the open average beats the frozen candidate
and transition notebook by ≥0.5/100, loses no more than 1/100 on
unchanged lives vs the candidate, and leaves the earlier mixed and
ordinary guards intact. No tuning to the old Field Panel tapes.

## 23:21 UTC · negative branch and extra audit frozen before the report

On the open five-way transition menu, 20 pairs per shape, the frozen
candidate earned 58.09; Transitions earned 58.53. Adding a Bellman
planner while preserving the previous-outcome memory got 58.51–58.72.
All three variants missed the old mixed guard. More conditional states
or recoding actions by sensor parity did not fix the tradeoff. Stop.
In the lock case taking the previously unused action *twice* is needed
for evidence. The frozen policy chose the new winner on only 30%
of post-change opportunities. This is a genuine boundary, not a win.

The primary competition is frozen. Add a *separate* mixed notebook
(Stack) that averages predictions of sensor keys, remembered cues and
a two-state transition planner with local evidence. No tuning. Include
it whether it does better or worse. Also ask how often the explicit
price of neglect reverses a decision on the unchanged branch. In the
tariff case distinguish the frequency of checks from the part immediately
induced by this term; neither indicates awareness of the hidden event.
Verify all the candidate's actual choices against its original ledger.

A separate integration experiment will try the same mechanism on more
than two actions and bounded rewards. Do not silently use this as a
replacement for the registered actor or the installed default.

## 23:35 UTC · why no second controller in the primary study

Simple transition-specific optimism, a deliberate second check, and
estimating the value of learning the best long-run action cycle all
improved access to some dormant sequences on the open matrix. They
did not clear the combined cost, acquisition and retention guard.
Example: planning with a one-observation knowledge gradient raised
post-lock use to 79% vs 30%, but hold reward across the menu fell
from 55.21 to 54.29. The best small-run structural variation gave
59.05 vs Transitions 58.53. On an extension with 64 pairs per shape
it scored only 58.35 against the simpler Blend (58.80) and Transitions
(58.19). No promotion. A trajectory-aware graph on the multi-action
practice menu also failed the cost/transfer check against a whole-trip
notebook. Keep both travel and double-action challenges in a fresh
transfer check of the **original lifted policy**, not a winner picked
afterwards. This check is separate from the frozen Revisit 1.0.

## 23:44 UTC · frozen adjudication: near, not enough

Frozen source fa65ade, all 1,104 blocks complete. 23 fixed actors,
737,280 real decisions apiece, no wall-time censoring. The five
workers used 1,988.46 wall seconds, 9,922.45 CPU seconds; the
independent payout replay took 82.61 seconds. A separate lift of
the policy into the public interface on research/revisit-core
(3f3f4b3) generated exactly the same actions and rewards on **all**
3,456 binary lives. The study actor remains fixed; neither it nor
a later challenger becomes the default.

| Registered, equally weighted | Earned/100 | Stable | Improved | Reed | Stone | Tide |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Revisit | 60.483 | 57.252 | 63.714 | 60.185 | 60.685 | 60.578 |
| Previous best Renew | 57.512 | 54.665 | 60.359 | 57.167 | 57.477 | 57.890 |
| Same sensor views alone | 59.532 | 55.838 | 63.225 | 59.169 | 59.630 | 59.796 |

Revisit minus Renew: **+2.971** [2.820, 3.122]. Versus the best
fixed simple control Views: **+.951** [.846, 1.057]. Steady +1.414,
and +1.871 after the hidden date in the same steady worlds. But on
the improved branch *after the change*, **−.024** [−.248, .199].
This is indistinguishable from a tie, not evidence that the whole
approach is harmful. It still **fails** the registered positive-mean
condition. Do not remove that condition or rename the result a pass.

The plain case: 89.63% hold, 70.67% use of the newly best alternative
vs 38.43% Renew and 71.10% Views. 91.15% of first trials in the
first third. Before any change, cheaper conditions get +13.89 pp
[11.79, 15.99] more trials. Only 4.51 pp extra trials at low price
are directly attributed to strict reversals by the explicit age
bonus; .67 pp more reversals suppressed trials there. The interaction
of changing estimates and thinning also matters. Don't equate the
total contrast to the direct effect of one code path.

Separate challenger Stack (shared views, earlier readings and a
transition notebook) scores **59.828**, paired difference in favor of
Revisit +.655 [.539, .771], post-change +1.433, steady +.353.
A stronger overall control does not supersede the failure vs Views.
The separate multi-action experiment passed its simple gate by .00275
beyond the required margin: +.50275 [.245, .761]. Its protocol
therefore allows the installed-controller comparison. The transfer
losses on tunnel and ring are substantial and must be kept visible.

## Where to go next

The phase split falsifies a tempting explanation: the total gain did
not require better testing of alternatives. The six current-frame
scenarios were **−.300** against Views alone. The gains were from
memory and learning a transition. In the return scene a strong habit
was helpful while the toll remained (+9.99/100 after the boundary),
but it cost −7.31/100 when the toll disappeared. The amnesic baseline
often simply took continuously; it therefore stumbled into the new
best strategy. A truthful fix must keep the habit AND observe when
it stops being useful. Do not add a flag for this scenario.

First try improving the learner of a relevant fact, not adding another
layer of task-specific control. New cheap discriminator: all equality
partitions of the four action × binary-fact cells, or a more compact
shared contrast, compared with Views in the exposed menu. Also compare
an approximate restless-arm retirement price, where waiting continues
to change the posterior instead of freezing an unplayed arm. Discard
each if it adds no clear gain. Before another expensive qualification
require +.5/100 **after** hidden improvement vs Views on an independent
development stream as well as a positive current-frame result, no
loss >1 on steady lives and the previous mixed guard. Include Revisit
and Stack in the next comparison. Keep the earlier evidence complete.

## Transfer and package check

At 23:56 UTC the multi-action transfer replay and installed comparison
completed. This is a separate **pass**, not a substitute for the failed
binary claim. One pre-registered actor, 276,480 real decisions per
controller, equal populations, no fallback to a specialist.

| Actor | 3 actions | 4 actions | Both /100 |
| --- | ---: | ---: | ---: |
| Public opt-in | 59.13 | 57.46 | 58.29 |
| Best simple overall (Views) | 58.71 | 56.87 | 57.79 |
| Default package | 48.48 | 45.53 | 47.01 |

Compared with Views the paired lifetime gain is +.50275 [95% .245,
.761], conservative lower +.05155. Post-improvement +.401 [−.112,
.914] passes the mean rule but is uncertain. Against the unchanged
package +11.285 [10.785, 11.786]. Weighted by all nine scenes; **one**
movement scene (path) supplies +8.07 per 100 on its own and thus
more than the whole net advantage over Views. In seven of nine
scenes at least one simple alternative does better. Ring loses 3.29
to a local table, tunnel loses 4.55 to trip excess. The opt-in actor
must not become the default on this evidence alone.

Built the wheel from a clean archive, installed without dependency
downloads in an isolated target, ran the unchanged and optional
`python -m graph_agent` entry points and 20 package/API tests.
The separate study replay includes corrected action and reward
coordinates and both branches, not a rescore of the binary study.

## New cheap discriminators

The complete partitions, the action-swap direction and a discounted
waiting-price index do not clear development. With 256 plain pairs
the approximation priced unobserved alternatives too conservatively
(64.46 vs 65.25, delay about 37 vs 13 decisions). Extra optimistic
credit after a surprising paid win also does not help: on 768 pairs
retaining the previous age in proportion to surprise scored 64.89
vs 64.91. Do not send these ideas to full qualification.

A useful uncertainty decomposition is the expected squared age premium
**plus disagreement** between the predictions of the live sensor
projections. On its own it is a simple notebook, hence a rival, not
evidence of a new intelligence. Let a conditional history also keep its
own evidence debt when the contemplated action would actually keep
the actor in that history. In 32 fresh development bundles this gave
60.38 vs 60.14 for the first candidate and 59.32 for Views. But the
post-improvement advantage against Views was only +.31, short of the
new development requirement. The shadow of a future test or a
discounted value function can shift adoption sooner at the expense
of **not acquiring** the original habit. Not sufficient.


## 00:04 UTC · where the opportunity went

`python -m revisit.bottleneck <registered>` partitions expected
loss vs a finite-schedule rate oracle. This is diagnostic only, never
a replacement for earned reward. Count per 100 **whole-life** choices;
a post-boundary term is its contribution, not per 100 remaining steps.
The oracle sees future rates and deterministic effects of actions, **not**
their realized coins. Use dynamic programming: sum of optimal value
minus Q of each real action telescopes to the oracle minus the expected
reward on that exact trajectory. On unchanged twins the two columns
are after the unused boundary only. For improved twins, "access" and
"wait" end at the first actionable test, "draws" ends with the first
outcome that actually differs from the matched unchanged world, and
"after" begins on the next choice. The learner sees no such partitions.

**Return:** loss on the improved target was 4.06. Of this, **3.59**
was still waiting at an eligible state for the first test, .03 for
reaching one, .28 after a test but before outcomes differed and .15
after the first difference. Faster learning *after* a difference
cannot recover more than the last .15. Compare the discounted
transition notebook: setup losses 1.31 vs 2.80 for Revisit, wait
2.42 vs 3.59, but 7.56 after revelation in tariff vs 2.13. It is not
a universal replacement. Current-fact losses concentrate in initial
learning (3.67 for bit, 4.37 for pair) and in safety after new
evidence. Preserve the context pooling while learning a better clock
for specific conditional assertions. Retire the separate follow-up
premiums, fixed inverse-precision decay, inspection intervals and
delayed-cue model replacements: none cleared the joint guards.


## 00:09 UTC · experimental decision #2

The cue assignment and ordered feedback API remain unchanged. Candidate
704d88a has four deltas, no world-specific dispatch:

* Ordinary interpretation risk = square root of the weighted sum of
  squared deviations of predictions plus price² times expected missed
  visits. This step alone is **Radar**, a new simple rival.
* A site must have seen the **same action** in different predecessor
  histories before a conditional claim buys planning credit. Shrink
  its predictive vote by the excess standardized variation above one
  unit per extra fitted mean. This is a conservative reliability
  heuristic, not a significance test with discounted samples.
* Replace the ordinary uncertainty premium with the conditional
  missed-edge premium in proportion to overlap of present and
  predicted history. A repeated action might be familiar while
  **repeating it after itself** is new. No hidden real-time clocks.
* Do not use exit differences when posterior odds still favor
  independence. Distinguish forecast disagreement and age in the
  explanation; a strict recheck now removes age alone.

The scratch and packaged candidates both reached 61.29 vs Views 60.17
on 32 open bundles, +.80 after changes and +.04 on current frames.
Mixed 58.82, 79.27% adoption, 86.8% advice. Margins on direct frames
and mixed are too close to assume. A new small development screen
(`revisit.riskdev`) is cheaper than an expensive qualification. Use 16
independent bundles × 3 populations and **require the same hurdles**
as previously set: +.5/100 after change vs Views, positive current
frames vs Views, no >1 steady loss, existing mixed guard. Report
return acquisition, hold, adoption and delay separately. If not clear,
stop this proposal as a universal improvement. Use the result as
evidence of where to rethink; no search over nearby constants.


## 00:17 UTC · outcome of cheap discriminator

**Stopped.** Candidate 704d88a scored 61.31 per 100 actions vs the
strongest sensory notebook in this screen (Radar, 60.29) and vs
Views (60.28). The paid margin after hidden changes was +.778 vs
Views [95% +.313,+1.242] with positive point estimates in all three
populations. The *current* six families, where remembering something
else cannot buy the result, cost −.202 [−.461,+.056], negative in all
three populations. Prespecified gate failed. This candidate stays
off the expensive queue.

The conditional claim changed **when** a check happened, not merely
its outcome: after a hidden release, delay 27.75 → 13.62 vs v1,
adoption 83.86 → 90.32%. Acquisition 74.83% for both, continued
alternation on unchanged twins 83.48 → 80.34%. Reaching the new
choice sooner incurred a visible cost. These are exposed dev numbers,
not confirmation.

A cheap experiment on an earlier open stream suggested that
when replaying a prior sensory report, using that very column's
present value as part of the address fragments the stored rule.
Reuse the report when other current coordinates agree. Check the
opposite case where the current reading is *also* necessary; a
cheaper table need not be universally right. The current-price
problem is distinct: even a stronger sensory table can suffer
from changing forecasts for the wrong historical reason. Inspect
admission of a causal vote *before* qualification.


## 00:25 UTC · experimental decision #3

No universal claim from the exploratory competition. Exact split
evidence, per-state and global posterior gates, richer partitions,
nested history forecasts and optimistic scores based on disagreement
in regret instead of rates each hurt at least one of the paid outcome,
return acquisition or direct-prediction screens. Stop iterating on
those variants.

**432c3d7** takes a different view of a stale fact. Keep a survival
weight s = retention^missed. Two accounts before the next test:
the old paid rate p still applies, or the option is uncertain (.5).
Predict s p + (1-s) .5. Once a real outcome arrives retain the old
counts in proportion to the posterior responsibility of persistence:
s L(r|p) / [s L(r|p) + (1-s) .5]. Add that outcome exactly once. The
subsequent collapse to a single row is approximate. No win for waiting.

Challenge ordinary groupings with each one-column or two-column
contrast, either as a context or predicting a relation to a pair of
actions. This is a prior for simple relations (including **parity**),
not learning arbitrary feature logic from scratch. Give this exact
sensory representation, uncertainty and retest law to a **Linked**
notebook as a rival. Prior sensory reports ignore the present reading
in the slot being recalled. A paid historical forecast must have
improved its odds against the ordinary one to influence planning.
Require 9:1 evidence for action-dependent exits before using their
value. Do not equate any of these estimates with proven causality.

On a heavily exposed sandbox (48 bundles), the scratch version
scored 61.47 vs Views 60.27, post-change 72.65 vs 71.66; direct
63.76 vs 63.69 (Linked 63.96). Return acquired 78.82%, held 82.70%,
adopted 90.88%, delay 16.10. Existing mixed guard 59.48, advice
89.97%, improved 85.69%. The tiny direct margin is an obvious risk.
Keep the same economic development hurdles and sample sizes with
freshly named streams (`python -m revisit.riskdev --study links`).
Report the candidate's own strong direct-only notebook independently
too. No new calendar feature. No retest with another seed on failure.


## 00:27 UTC · submit 432c3d7 for the independent comparison

The new named-stream screen passed (`open-links.json`).
Earnings 61.52 vs Views 60.13, Linked 60.56, Stack 60.40,
first-night Revisit 61.09. Paired post-change advantage vs Views
+1.033 [95% .596,1.471]. Current-only +.144 [−.103,+.392];
all three point estimates positive. Existing mixed 59.48, improved
85.69%, advice 89.97%, early advice 78.99%. Return acquired 83.68%,
maintained 86.64%, adopted after release 89.45%, delay 15.73 vs
26.21. **Linked** is a serious threat: its current-only payout
64.49 vs our 64.16, post-change overall 72.49 vs our 72.60.
Add it as a mandatory rival and retain the first failure. The new
comparison is specified in [COMPETITION.md](COMPETITION.md).


## A harsher interpretation: no letdown at all

**Separate characterization, not a rescue or an extra gate.** The
second contest's notebook stage passed (60.982 vs 60.127). Historical
prototypes have not been scored yet. The incumbent's payout *law*
never changes there, but random zeroes still happen. In 187/192 plain
lives removing the explicit age premium reversed the first post-change
test, yet just 7/192 also had two earlier samples of each alternative,
worse empirical returns from the challenger, **and an immediate last
success with the incumbent**. It is not enough to show the strong case
by pointing to an example. Remove even random letdowns.

Hold the incumbent payout exactly fixed at .55, .65, .75 or .85.
Give .15 or .35 on the inferior arm until a hidden cut, .95 after;
the unused twin stays inferior. No observation noise in these
fractional payoffs. 384 real turns. Equal weight for every possible
cut from 96 through 255 inclusive, both action polarities, and a
constant frame or three random irrelevant bits. Same schedule and
charged turn for all. One pre-fixed actor seed per case, all 32
cases reported; no treating the 160 cuts sharing a trajectory as
independent replicates. See `revisit.quiet` for an exact shared-prefix
computation: it must give the same answer as separate lives, not a
clairvoyant reward.

Compare the frozen winner of the fast stage, its sensory table, its
no-clock and no-price variants, and last-payout tables with 16, 36 or
64 untried opportunities before checking a known option, blind to
time of change. The latter are deliberately strong on this domain.
The aim is to show where and how promptly the controller voluntarily
changes its mind, at what cost in the absence of change, whether it
will then use a better option, and where the levels depend on the
environment mix. Changing settings to win this test is out of scope.


## 00:46 UTC · observed counterexample and a separate resolution check

The no-letdown sweep found a boundary. On the fixed-incumbent grid
the fast-stage candidate tested on 100% of cut dates (95.14% in the
first remaining third). In 99.57% it had already tried both before
the cut and age strictly changed the comparison. But when a steady
.85 was challenged by .95, the new choice was used on **45.23%**
of the last twelve turns. Earnings 74.815 vs a fixed-period table
75.222. This failure is real even if the binary study passes.

Example: repeat one frame, constant .85 on action 1, action 0
.15 → .95 on turn 118, actor seed 14. At turn 150 it tries action
0 and receives .95; after the 75-turn gap almost none of the old
evidence applies. Treating the meter as noisy as a binary draw
pulls the estimate back to .721. A second .95 arrives on turn 221;
the estimate is .729. It keeps retesting, never switching for good.

**2c32b76**, a separate opt-in branch. Under arbitrary bounded reward
r, with mean p and effective mass n, n p(1−p) − Σ r(1−r) is the
within-action residual sum of squares. Use the ratio of residual sum
to its maximum, pooling actions *after* centering and adding .25 to
both, as the strength of the neutral prior. The old and new update
are identical for any binary history, because all r(1−r) are zero.
No increase in stored trial count, extra observation or known scale.
The shared reliability assumption may fail for heterogeneous actions.

On an exposed nine-tape pilot, retaining the most recent payoff
rather than a mean also helped exact values, but lost 1.71 rewards
per 100 on a mixture. Per-action dispersion did worse on four of
seven kinds than the simpler pooled estimate. Use only the latter.
Independent study below. Never replace the previous actor in either
binary contest, and never count dates of a single life as independent.

**Decision frozen before fresh cases.** Keep the change only if:

1. A repeat of the known deterministic grid improves ≥.4 reward/100
   overall against 432c3d7, does not cost >.25 on unchanged lives,
   covers ≥90% of first-thirds and ≥90% of end use at .85. This is a
   bug check, not confirmation.
2. On new cases, improve ≥.20 reward/100 overall over 432c3d7, with
   positive paired lower bounds (mean −2 SE) over life and after a
   change; unchanged-life lower bound >−.50 and no channel's mean
   lifetime loss beyond −.75. Report the sensory-only competitor
   with exactly the same correction; no universal superiority claim.
   Stratify by population. Each of 32 independent bundles per stratum
   includes six paired lives: exact fractions, bounded readout jitter,
   an average of four Bernoulli samples as one observation, a random
   mixture of precise and binary readings, and either option alone
   measured noiselessly. Equal weight per channel, world, bundle and
   population. Anonymous constant (176 decisions), distractors (248),
   or a randomly encoded signal selecting the incumbent (320).
   Usual p ∈ [.56,.89], inferior q ∈ [.04,min(.50,p−.15)], improved
   r ∈ [p+.04,min(.99,p+.35)], independent cut in middle third.
   The prior binary studies never see these new cases.
3. Verify exactly all 746,496 paid choices/outcomes of 432c3d7 in
   the second contest. No repetition of historical agents. Retain
   both old and new product sources in the evidence if promoted.

A failure stops this particular edit. The main decision still rests
on the earlier immutable comparison.


## One choice, different quotes

Extra diagnostic, not an additional gate. The registered 18.24%
versus 7.02% difference is over different opportunities. Was it
actually sensitive to a price cue at a **fixed experienced state**,
or principally to their distinct schedules? In each of the 192
tariff lives, use all of the last 16 states before the cutoff. Hold
the entire paid history, RNG and two other bits fixed. Compare the
observed choice with a shadow choice toggling only the price cue;
then compare to toggling each irrelevant bit. No shadow ever receives
an outcome. Check the observed actions and payments against the ledger.
Record both switch directions, not only favorable ones. A secondary
subset requires ≥2 prior paid samples of the shared alternative and
its empirical rate below both observed incumbent rates. Cost refers
to an observed cue associated with a historically different cost;
this does not reveal a counterfactual future profit or prove optimal
timing. Switching a bit can violate the original run length: this is
a response to a stimulus, not a new natural lifetime.

## Decision

**Keep 5654bc7 as an optional policy. Do not replace the default.**
The second [registered comparison](COMPETITION.md) passed on three
new populations of nine known task families. No feedback signal marks
the improvement. All retests are ordinary paid choices. The first
comparison above still failed. Neither result measures general
intelligence or warrants tuning on these streams again.

| Policy | Earned / 100 | Candidate minus policy | Ash | Salt | Loam | After improvement | Stable | Stable after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Candidate | 60.982 | | | | | | | |
| Stack | 60.127 | +0.855 | +1.007 | +0.903 | +0.656 | +2.222 | +0.331 | +0.131 |
| Linked | 59.892 | +1.089 | +1.122 | +1.143 | +1.003 | +0.391 | +1.443 | +1.780 |
| Views | 59.721 | +1.260 | +1.186 | +1.275 | +1.320 | +0.957 | +1.480 | +1.793 |
| Renew | 57.861 | +3.120 | +3.192 | +3.244 | +2.925 | +4.620 | +2.417 | +1.632 |
| Outcome | 57.770 | +3.212 | +3.417 | +3.257 | +2.960 | +5.108 | +2.319 | +1.441 |
| Effect | 57.610 | +3.371 | +3.490 | +3.468 | +3.155 | +5.008 | +2.572 | +1.682 |
| Interim Revisit | 60.720 | +0.262 | +0.370 | +0.257 | +0.158 | +0.978 | −0.032 | −0.212 |

All columns after Earned are **differences** in reward per 100 relevant
actions. Equal weights for populations, then bundles, families and
twins. Pooling all choices instead gives 61.061 vs 60.232 (Stack)
and 57.961 (Renew). Descriptive paired ±2 SE intervals for the
lifetime differences: Stack [0.740, 0.970], Renew [2.969, 3.272],
interim [0.160, 0.364]. Against all 15 books, three prototypes and
the interim, **all** precommitted gates passed, including positive
post-change means; no claim of a positive lower bound for every
post-change contrast. Worst 3.75 SE lower bounds for stable whole /
stable after: −0.218 / −0.477 (both vs interim), above −1.

* One family with no signal at all: old habit 89.97%, held 90.36%,
  new option used 73.59% vs 66.59% (Stack) and 37.58% (Renew).
  Delay to first attempt: 11.48 vs 14.52 and 26.04 actions.
  All 192 tried it; 96.35% within the first remaining third. Only
  69.79% also met the stronger joint learning and end-use criterion.
  Age strictly reversed the comparison on 187 first attempts; only 7
  passed the extra observed-history guard including a recent success.
* Cost: 18.24% attempts in cheap conditions vs 7.02% in dear ones
  before the change. With the same experience and random state,
  changing only the quoted price cue gave 15.30% vs 2.90% (3,072
  paired decisions in 192 lives, net +12.40 pp [9.96, 14.84]).
  An irrelevant bit also flipped 9.64% of individual choices. The
  first statistic is a **signed difference**, the latter a **flip
  rate**. Sensitivity is real; perfect nuisance invariance is not.
* Return after a toll vanishes: acquisition / held alternation /
  new behavior 78.91 / 81.64 / 91.57%. Delay 13.52 vs 24.69
  (interim); held alternation was previously better (86.88%).
* Removing both clock mechanisms gives up 6.306 per 100 **after**
  improvements, but earns 0.338 more over an entirely stable life.
  Removing only the price premium gives up 3.243 and saves 0.528.
  In a linear reweighting of these exact worlds the two break-even
  improvement rates are 9.6% and 25.9%. The 50:50 result need not
  hold in a very stable world. The two deletions are not independent
  opponents; their stable-after 3.75 SE floors (−1.13 and −1.15)
  would not satisfy the external-opponent margin.
* This is not a clean sweep. The strongest book overall (Stack)
  wins three of nine families. Against the policy's own sensory-only
  table, Linked, the six current-frame tasks are **−0.186**
  [−0.282, −0.090] and −0.002 vs Views. Removing market (+5.23) and
  return (+4.73) leaves −0.023 against Linked. The reason to carry
  history is *conditional* information, not a uniform improvement.
  No convincing pooled gain from motion or the separate return clock
  on these nine families; do not credit them with the headline win.

**Graded rewards.** The separately frozen correction passed all three
tests. On the exposed fixed grid: 75.344 vs 74.815 and 75.222 for
period-64, 100% end use at .85, 93.71% within the first remaining
third. It is slower (22.76 vs 20.18 steps); a stable life still
costs 1.19/100 relative to always taking the known best. On 576 fresh
pairs (285,696 paid actions per policy) the gain vs the frozen binary
candidate is +0.204 [0.123, 0.285], **barely** over the .20 criterion;
+0.596 after, +0.041 stable. Heterogeneous precision remains a weakness;
the equally corrected sensory table leads by 0.021 overall. All
746,496 binary actions **and payments** in the second comparison were
reproduced exactly by the delivered implementation.

**Boundaries, not further qualification.** On the exposed three- and
four-choice transfer the graded policy earns 58.493 vs 58.317
(previous), 57.790 (Views) and 47.008 (default). The first margin is
+0.176 [0.052, 0.300]. It trails Views on four families;
without path the advantage becomes −0.238. On tunnel it scores 47.66
vs 48.66 (Views), even below the default's 48.26. The exposed
Field Panel 1.0 gives 68.190, 6/7 for the frozen candidate; resource
acquisition 59.90% misses 70%. Neither exposed check is fresh evidence.

**Cost and custody.** The independent second comparison took 517 s
for the notebook stage, then 663 s for the prototypes, 1,180 s total
wall time excluding handoff (5,708 worker CPU seconds). There are
1,728 pairs per policy, 28 policies including the eight removals,
20,901,888 real choices. Source signature starts f6ffc870, immutable
policy bed0dccb (975b076), graded 0b6349ff (5654bc7), summary SHA-256
a990ec0ba555948dfd579358d949f61763b9c4ca80cb94590f6dcf3b10d7ee0e.
The product changes just the optional controller, its CLI selection,
tests and README. The evaluation code and all runs stay separate.
No publication. The next discriminator should concern a **paid route
through an ambiguous intermediate state**, not another retest schedule.
