# Which past still counts here?

## Start here

The current research candidate is
[EventAgent](../development/research/event_agent.py) with `share=True`,
**not** a replacement for the installed Agent. It compares competing
predictions of the same reward. Was the action itself becoming less
useful? Did the previous action reveal an answer? Does an older event
still matter after other work? Which parts of the present must match?
The questions are supplied; weights come from chosen outcomes.

From `development/`, a minimal interaction with three binary sensors,
two possible actions and a final reward channel:

```python
from research.event_agent import EventAgent

agent = EventAgent(3, seed=7, share=True)
action = agent.step((1, 0, 1, 0.5))  # no previous reward
after = (0, 1, 1, 1)                # example next observation and reward
agent.learn(after)
next_action = agent.step(after)
print(agent.last_decision.explain())
```

For a trained example, run
`python -m eval.scripts.revision_transfer --example 0`. In the common
world at choice 319, the forecast is .533 vs .814. Flipping only the
relevant remembered value gives .885 vs .529. This probes the forecast,
not the return from taking an unobserved action.

- [Useful work while remembering](#useful-work-between-cue-and-choice-result):
  gains on 16 fresh histories, but a costly lag after remapping.
- [Selective sharing](#transfer-result): the same changing bit can be
  irrelevant in one environment and reverse the answer in another.
- [Retention failure](#original-mixed-life-with-the-new-event-memory):
  remembering an answer does not guarantee paying for one.
- [A planning intervention](#why-did-paying-for-an-answer-regress)
  tests the failure without changing the research candidate.

All experiments here are small, binary and one outstanding event at
a time. No test establishes open-ended concept discovery.

## Starting question

In the [previous mixed stream](QUIET.md#one-life-result) one learner
could use delayed answers but picked the better **immediate** action
only 62.5% of the time after a reversal. On the first four saved tapes
it still ranked the old action higher on immediate payoff on 30 of the
first 32 post-change encounters. All 30 times it took that action.
This points to the prediction, not just distraction from planning.
Four inspected tapes are a diagnosis, not a population estimate.

The previous model splits payoffs by the preceding action before
asking which preceding bits matter. Ordinary outcome counts on each
path can retain stale experience indefinitely. A real failure may
then be evidence in only one of several different histories.

## A competing explanation, not a second policy

[RevisionAgent](../development/research/revision_agent.py) asks whether
just the current scene and action suffice, allowing their payoffs to
change. Compare this with the entire path-dependent forecast of the
[earlier actor](../development/research/origin_agent.py). One trajectory,
one action, one reward, two predictions of that **same** observation.
There are no change announcements, task names or externally forced
checks. The installed controller is unchanged.

- One ordinary memory per current binary frame. Consider alternative
  start dates of the current period. For each date keep action counts
  since then. Estimate a success rate as (wins + 1/2)/(attempts + 1).
- On each local visit, bet 0.005 on a fresh period with two unknown
  rates. The previous periods share the rest according to their current
  weights. Multiply each by the likelihood of the actual outcome under
  the chosen action **before** adding it. Keep the 16 largest masses
  and normalize. This last step is approximate: a discarded start
  cannot return. With no limit, the update agrees with summing over
  all segmentations in [a small exact test](../development/tests/test_revision_agent.py).
- The two actions share a *possible* date of change, not a reward or
  a presumed reversal. A string of failures on one can remove past
  evidence against the other. It gives the other no fictitious wins.
  Visits elsewhere never advance this clock.
- For each frame compare ordinary and path predictions starting at
  equal weight. Reweight by predictive likelihood and let 0.005 of
  the mass return to the equal prior after each observation. These
  two 0.005 rates are assumptions, not estimated change frequencies.
- Use the resulting means for the current decision. At a hypothetical
  destination draw between the ordinary prediction and the existing
  path model, once for both possible signals. The ordinary prediction
  uses its means. Never feed an imagined outcome into either memory.

Short design pilots were excluded from the following comparisons.
They tried substituting the shared estimate inside every path, which
risked harming the delayed response, and competing with the complete
path prediction instead. The latter is the candidate. A bounded list
of 16 start dates limits work independently of total visits here; the
number of scenes and the cost of pair questions are **not** bounded
independently of the sensor count.

## One place: a matched fork

[Probe](../development/eval/scripts/revision_probe.py). Use 48 fresh
histories. Generate a constant anonymous frame, random action labels,
a training length of 72 to 120 and a shared random number per step.
Copy the **same learned state and random generator** after training
to give it 48 more steps under each possible continuation. Neither
the change nor the copy is an input to the learner. Check that the
actions agree until the first observable difference, even when it
never comes.

- 80% versus 20%: same, reverse the rates, or reverse for only five
  visits. The temporary and lasting reversals must look identical for
  those five experiences. The unchanged and brief worlds measure costs.
- 65% versus 35%: same, reverse, or improve **only** the worse action
  to 95%. A learner sticking to the incumbent sees no change in that
  last world. These worlds reuse the same random draws; they are not
  independent replications.
- **Paths** is the previous pair-aware controller. **Fixed** is the new
  one with a single start date. **Fade** replaces the new start-date
  model with two counts retaining 95% of evidence per visit. All three
  planning comparisons keep the earlier path model and planner.
  **Direct** ignores all delayed effects and picks by the new ordinary
  means alone. **Thompson** does no planning either: draw from two
  beta distributions using the same 95% retention. **Revise** is the
  full candidate. The two nonplanners are especially appropriate here.

Primary: average post-fork reward per action after the 80/20 reversal
against paths and simpler alternatives. Report the other continuations
separately, along with choices in the first 8 and last 16 steps. Use
paired standard errors across tapes, not steps. No tuning to these
outcomes. A stable tape is not an independent training run for every
continuation.

### Fork results

[Saved trials](../development/results/revision/fork.csv). Better-action
frequency on the 48 post-fork choices. A lucky reward need not indicate a
correct choice.

| World | Paths | Fixed | Fade | Direct | Thompson | Revise |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged 80/20 | .964 | .998 | .994 | .996 | .929 | .995 |
| Reversed 80/20 | .607 | .589 | .724 | .806 | .704 | .812 |
| Five reversed visits | .850 | .875 | .863 | .860 | .813 | .865 |
| Unchanged 65/35 | .830 | .941 | .926 | .916 | .817 | .950 |
| Reversed 65/35 | .384 | .209 | .506 | .431 | .580 | .425 |
| Only the alternative improved | .279 | .106 | .360 | .090 | .717 | .186 |

On the strong reversal, mean reward was .6892 vs .5681 for paths
(+.1211, paired SE .0147; 42 wins, 1 tie), .5538 for fixed, .6389 for
fade and .6302 for Thompson. **Direct** reached .6845 (+.0048 for the
full actor, SE .0130). Planning does not explain the gain here. Revise
chose correctly only .201 in the first 8 visits, then .992 over the
last 16. The gain is not instant detection.

On the transient reversal mean reward differed by +.0069 (.0100) vs
paths and -.0082 (.0056) vs fixed. On the weaker permanent reversal
Revise earned .4996 vs Thompson's .5382. When only a disfavored action
improved, Revise earned .7118 vs .8698 for Thompson, while doing better
on their unchanged twin (.6445 vs .6107). A change in the action being
taken and one that can only be seen by trying something else are
different problems.

```sh
python -m eval.scripts.revision_probe --example 0
python -m eval.scripts.revision_probe --read results/revision/fork.csv
python -m eval.scripts.revision_probe --workers 4 --save /tmp/fresh-fork.csv
```

## One actor, simultaneous opportunities

Use the [original mixed-life test](QUIET.md#one-stream-not-just-one-configuration)
unchanged. [Runner](../development/eval/scripts/revision_life.py) reuses the
24 old paths scores, with a field-by-field check on one regenerated
life, then runs fixed, fade and revise. No resets between 720 encounters.
One real outcome per action. Primary: correct immediate choices after
their reversal and lifetime reward per encounter vs paths. Report all
other segment outcomes, not just immediate gains. Because these are
exactly the tapes that identified the weakness, this is a retention
check and ablation, **not** an independent test of generalization.

### Mixed-life result

[Matched segments](../development/results/revision/life.csv). Chosen
fraction after the **immediate reversal** rose from .625 (paths) to
.801 (revise), vs .524 (fixed) and .682 (fade). Estimated gain over
paths averaging within-life differences: +.1754, paired SE .0268.

**Overall the new actor did not win.** Reward per encounter was 1.1438
vs 1.1511 for paths (-.0073, SE .0054, 10/24 wins), 1.1306 for fixed
and 1.1429 for fade. Contributions to the difference vs paths, per
encounter across the whole life:

| Component | Difference | Paired SE |
|---|---:|---:|
| Direct | +.0091 | .0011 |
| Route | +.0019 | .0007 |
| Dormant opportunity | -.0112 | .0042 |
| Two-feature offer | -.0072 | .0035 |

In particular the actor bought .388 instead of .640 of the newly
useful dormant offers. When purchased they were used correctly .948
vs .957 of the time. This is not simply forgetting how to decode.
Attributing all the loss to the new weight would be premature: it
also changes what the actor chooses and, consequently, what it sees.

```sh
python -m eval.scripts.revision_life --read results/revision/life.csv
python -m eval.scripts.revision_life --workers 4 --save /tmp/fresh-revision-life.csv
```

## Further back than the previous action

The immediate-reward contest exposed a more basic assumption: to
revisit a belief about an outcome, the agent needs to have retained
something that predicts it. In this branch all path-conditioned
questions started just **one** observation ago. A separate, goal-only
design review suggested hiding a brief cue behind an unpredictable
number of distractions and then changing its meaning without warning.

[EventAgent](../development/research/event_agent.py) adds a family of
bounded questions: **the last time bit i had value v, what was bit j?**
Use all ordered pairs of distinct bits and both values. Keep at most
two frame references per sensor, not an episode log. The acting code
knows no trigger index, correct bit, delay or preferred action. This
question family *was* designed after seeing the proposed challenge.
The learner assigns it credit; it did not invent the language.

Compare three explanations in **one** competition at the current scene:

- Path prediction (initial weight 1/2), unchanged from the previous
  cycle. It can condition on the immediate signal and the path taken.
- Ordinary prediction (1/4) from the bounded alternative starts above.
- Event questions (1/4 in total regardless of count). Each has four
  simple discounted counts indexed by remembered value and chosen
  action. Keep .95 of the evidence per local visit as in the fade
  control. Before an event has occurred it predicts .5. Do not silently
  treat it as a remembered zero.

Use the same likelihood comparison and planning rule as before, now
over all these alternatives. Read the registers before acting. Imagine
the current frame being written for a hypothetical next step; do not
write anything for real until the action has been taken and its real
outcome scored. A new frame cannot explain its own preceding reward.
Storage for the questions is quadratic per distinct current scene.

Exploratory pilots on excluded tapes tried more elaborate changes to
dormant uncertainty and sampling the ordinary rates. Some recovered
more silent changes but none showed a convincing advantage across
settings. They did not select the reported main policy. A small
single-remapping pilot compared sampling the combined memory at a
future destination to always sampling its path part. Use the former:
the forecast offered to the planner should match the memory the
actor will actually have.

### Hidden remapping protocol

[Behavioral test](../development/eval/scripts/revision_blind.py).
After an excluded timing pilot, 24 new independent tapes. Each has
320 trials in one continuing stream with two unannounced switches
(uniform draws at 92..124 and 200..232, zero-based). The agent sees
three anonymously permuted and inverted bits. A flag and a random bit
appear together. Then 1 to 4 distractors overwrite the random bit.
At a choice marked by another flag, a better action earns with
probability .85, the other with .15. Which action is better depends
on the earlier random bit and a concealed polarity. The polarity
reverses at each switch. On every intervening step the actor also has
to choose; its reward is an unrelated fair coin. There are no episode
markers or changes in action availability. Report actual choice-step
reward because the remaining payoffs are identical across policies.

**Null twin:** same visible scenes and random numbers, but the better
action is determined by an independent hidden coin. An answer key in
the evaluator never enters the research controllers.

- **Revise** is the preceding model. **Last** keeps the same number
  and prior mass of register questions but writes all of them every
  step, independent of their trigger. Neither receives the true cue.
- **Informed** is a purposefully strong simple comparison. Tell it the
  correct cue and when the choice occurs. It estimates the four
  cue-action rates with the same .95 retention per choice, picks the
  higher estimate and receives no change dates or targeting rule.
- **Events** is the new candidate. Primary: actual choice reward vs
  revise, last and informed. Also report correct actions in the first
  24 choices after each switch, the last 32 of each phase and with
  3-4 distractors. Paired standard errors across tapes.
- As a diagnostic on late choices, flip **only** the reading of the
  true register in the frozen forecast. Count strict reversals of
  the two immediate payoff estimates. This tests reliance on a term,
  not a new closed-loop policy or the causality of a sensory bit.

The flags make timing observable and one register is sufficient by
construction. This setup cannot establish open-ended memory discovery.

### Hidden remapping result

[All histories](../development/results/revision/blind.csv). Fractions of
correct choices, not payoffs. Late = last 32 of **each** phase.

| Actor | All | First 24 after a switch | Late | 3-4 distractors | Null, all |
|---|---:|---:|---:|---:|---:|
| Revise | .492 | .497 | .494 | .490 | .490 |
| Last | .490 | .467 | .493 | .485 | .504 |
| Informed | .882 | .352 | 1.000 | .882 | .505 |
| Events | .738 | .219 | .960 | .735 | .494 |

Event memory earned .6654 per choice, ahead of revise by .1699
(paired SE .0074) and last by .1681 (.0077) on 24/24 histories each.
It lost to the informed counter by .1022 (.0066) on 24/24. It could
retain the right bit through several distractors, but its previous
mapping was badly misleading immediately after a reversal.

Late, the true register had mean weight .8122. Flipping only its
readout reversed the immediate preference .9310 of the time. In the
null twin those numbers were .0211 and .0178. On tape 0, choice 319,
the actor expected .514/.772. Changing just the stored bit in the
frozen readout made the estimates .762/.467. Neither this calculation
nor the answer key was used to update the policy.

```sh
python -m eval.scripts.revision_blind --example 0
python -m eval.scripts.revision_blind --read results/revision/blind.csv
python -m eval.scripts.revision_blind --workers 4 --save /tmp/fresh-blind.csv
```

## Must every current feature match?

The informed foil pooled over the irrelevant bit visible at the time
of choice. The learner did not. **That was part of the task**, not a
fair estimate of the cost of discovering *only* the right register.
A new candidate should learn when sharing is useful rather than being
told which visible bit to drop.

With `EventAgent(..., share=True)`, each event question can keep an
exact table or omit **any one** current bit. Half the initial weight
goes to exact lookup, half to all omissions together. Each omitted-bit
table can borrow from the two compatible frames. On a real observation,
first compare old predictions. Within each event reweight its possible
contexts by likelihood, with the same .005 renewal towards their prior.
Also score the event in the outer competition by its old weighted
prediction. Update the precise count and each of the distinct candidate
tables once. A borrowed prediction never creates a local observation or
changes the neighbor's local weights. The ordinary and path mechanisms
are unchanged. Tables cost up to cubic storage in sensor count per
scene. This cannot scale to arbitrary observations.

Three excluded pilot tapes tried sharing across current scenes and
using the older response maps on event readings. Sharing looked more
promising. Its evaluation below uses neither the pilot seeds nor the
earlier 24 remapping tapes.

### Transfer protocol

[Matched test](../development/eval/scripts/revision_transfer.py). Generate
24 new tapes with the same masked event structure and switches. The
common-mapping world uses a distractor bit at choice. In the opposite
world, on the **same sensory frames**, that previously irrelevant bit
reverses the meaning of the event. Compare share to separate (no pooling)
on choice-step reward in each world. Report overall and early recovery.
As a diagnostic, track the conditional weight on dropping the varying
bit for the true event question during the last 32 choices per phase.
This is a weight, not a rate of physically ignoring a sensor.

Two privileged controls know the earlier cue and the times to act:
informed uses one learner; informed-local keeps separate versions
for each current choice frame. Neither knows the current mapping or
its change dates. Like the candidate they only see chosen payoffs.

### Transfer result

[Fresh pairs](../development/results/revision/transfer.csv), fraction
of correct choices. The two columns within each world compare all
choices and the first 24 after each switch.

| Controller | Common | Early | Opposite | Early |
|---|---:|---:|---:|---:|
| Separate | .722 | .200 | .723 | .194 |
| Informed | .890 | .356 | .505 | .512 |
| Informed-local | .762 | .089 | .772 | .090 |
| Share | .815 | .379 | .753 | .293 |

When the current varying bit was irrelevant, sharing raised realized
reward per choice from .6548 to .7177 (+.0629, paired SE .0059; 23/24
wins). When that bit determined the meaning of the event, it raised
reward from .6568 to .6789 (+.0221, .0055; 18/24 wins). Conditional
on the true event question, mean late weight on omitting this bit was
**.6031 vs .0276**. The actor could reduce borrowing when it would be
misleading; the bit was not simply removed in both worlds.

The privileged controls qualify the claim. Informed pooling earned .7728
in the common world and lost in the opposite one (.5070). Partitioning
by the current frame earned .6829 and .6904 respectively. The same
unprivileged controller beat neither task's stronger informed control.
A controlled information advantage is not a generally optimal policy.

```sh
python -m eval.scripts.revision_transfer --example 0
python -m eval.scripts.revision_transfer --read results/revision/transfer.csv
python -m eval.scripts.revision_transfer --workers 4 --save /tmp/fresh-transfer2.csv
```

### Retention bar

[Return](../development/eval/scripts/revision_open.py) the very same
event controller with sharing to the original 24 mixed histories.
No altered priors, extra practice or task-specific switches. Repeat
neither earlier reference policy: use the saved results. Check total
return and the earlier failure after direct reversal. In particular
do not assume that remembering an event implies paying for another.

### Original mixed life with the new event memory

[Saved results](../development/results/revision/open.csv). Share earned
1.1395/encounter, vs 1.1511 for paths (-.0116, SE .0052; 8 wins and 1
tie in 24) and 1.1438 for revise (-.0043, .0054). After the immediate
reversal it picked correctly .793 vs .625 for paths, but it bought
only .384 of the newly useful dormant offers vs .640. Of those it
bought, it used .927 correctly. On new two-feature cue combinations
it used .998 of the purchased answers correctly.

Accounting in total reward/encounter vs paths: direct +.0083, route
+.0020, dormant -.0119 and two-feature cue -.0100. **The deficit in
seeking valuable experiences did not disappear.** Timing and selection
of purchases matter even when the last-window decoder looks good.

```sh
python -m eval.scripts.revision_open --read results/revision/open.csv
python -m eval.scripts.revision_open --workers 2 --save /tmp/fresh-revision-open.csv
```

## Remembering while doing useful work

An additional [uninterrupted challenge](../development/eval/scripts/revision_stress.py)
uses fresh tapes and the same three-sensor event problem. Replace
the intervening fair coins with another **real task**, not a delay
with no stakes. One action succeeds with probability .8, the other
.2, and the preference reverses once at a hidden trial from 136 to
184, independently of the two event remappings. Continue acting at
every step. The first frame in each trial still pays a fair coin.
The two task types have distinct sensory signatures, but neither a
task name nor a boundary is supplied to the unprivileged actors.

After an excluded timing pilot, compare 16 new histories of 320 trials.
Primary: total reward per actual action, comparing share to paths
and revise. Also report the direct and delayed choices separately,
including the first 48 direct decisions after their reversal. An
informed combination gets explicit cue values, decision times and
role labels. It uses the simple informed foil on delayed choices and
the pooled alternative-start estimate on immediate choices. Nobody
is given change dates. A negative-control run of share makes only the
delayed targets unrelated. Do not rank the null world by total reward.

### Useful work between cue and choice: result

[Sixteen fresh trajectories](../development/results/revision/stress.csv).
The same actor lives through every event and change in its trajectory.

| Policy | Reward / action | Immediate correct | First 48 after direct reversal | Delayed correct | First 24 after remap | Late delayed |
|---|---:|---:|---:|---:|---:|---:|
| Paths | .6359 | .9212 | .4128 | .5029 | .4857 | .5267 |
| Revise | .6520 | .9701 | .6419 | .5049 | .5013 | .5189 |
| Informed | .7138 | .9734 | .8411 | .8863 | .3320 | 1.0000 |
| Share | .6998 | .9664 | .6172 | .8164 | .3685 | .9857 |
| Share, unrelated delayed target | .6479 | .9640 | .6172 | .4980 | .5117 | .4896 |

Share earned more across the whole stream than paths (+.0638 per
action, paired SE .0037) and revise (+.0477, .0021) in **all 16**.
It lost to the explicitly informed control (-.0141, .0042; 1 win).
The high average for immediate choices hides a slower first 48.
Delayed choices still suffer just after remapping. The two tasks
coexist; this did not require working on several pending cues at once.

```sh
python -m eval.scripts.revision_stress --read results/revision/stress.csv
python -m eval.scripts.revision_stress --workers 3 --save /tmp/fresh-stress.csv
```

## Why did paying for an answer regress?

A discriminating follow-up on the **exposed** 24 mixed histories.
The full learner may dismiss a useful offer because most hypothetical
future responses ignore its path. Keep the learned memory and all real
decisions on arrival unchanged in form. For what-if plans alone, price
the drawn path response instead of sometimes drawing the ordinary or
event alternative. Draw all the same random numbers until policies
diverge. Then run each controller in its own closed loop.

This intervention deliberately makes imagined and actual forecasts
inconsistent. It is an isolated diagnosis, not a proposed default.
Compare lifetime reward, later useful purchases and costs of earlier
useless ones vs share and paths. A single excluded timing tape was
checked first. The comparison reuses old reference scores.

### Intervention on the mixed histories

[Recorded comparison](../development/results/revision/contrast.csv).
Forcing [path-only previews](../development/eval/scripts/revision_contrast.py)
raised the frequency of buying newly useful offers from .384 to .566,
while lowering the earlier useless rate from .250 to .212. The direct
choice after reversal remained strong (.811 vs .793). Overall reward
per encounter rose from 1.1395 to 1.1556 (+.0161, paired SE .0061;
17 wins/24). That accounts for much of the deficit on **these** lives,
not for superiority to the old paths control: +.0045, SE .0045, 13 wins.

This is a feedback intervention, not an explanation for every choice:
a changed first purchase can change the entire ensuing experience.

### Does the change still pay for itself?

[Fresh pairs](../development/eval/scripts/revision_quiet.py) after one
excluded timing pilot. Try 24 new tapes, one for each assignment of
the four scenes, using the earlier [silent opportunity](QUIET.md).
Each policy acts twice per trip, 640 trips per tape. The purchase costs
.2 in expected immediate reward. In one twin it never helps; in the
other the purchased answer becomes informative in **one** scene
between trips 256 and 384. The actor has no access to the date or to
which twin it is in. Check that behavior cannot diverge before the
first different outcome actually experienced.

Compare actual total reward per trip against share, the old paths
policy and a simple learner of immediate rates only. Report each world
and their equally weighted mean, paired by tape. Equal weighting is
a tradeoff chosen by the evaluator, not estimated by the actor.
Use the known price and measured successful uses as a secondary
check, not the agent's reward. The last window is 80 trips.

### Fresh silent opportunities: result

[Paired tapes](../development/results/revision/quiet.csv). Actual
reward per trip, then the price-adjusted check in parentheses.
The two rightmost columns show late purchases in the chosen scene,
not the fraction of correct replies after buying.

| Policy | Never useful | Becomes useful | Late, never | Late, useful |
|---|---:|---:|---:|---:|
| Paths | 1.1607 (1.1582) | 1.2061 (1.2073) | .103 | .887 |
| Myopic | 1.1852 (1.1796) | 1.1859 (1.1801) | .014 | .015 |
| Share | 1.1701 (1.1725) | 1.2052 (1.2057) | .068 | .778 |
| Imagine | 1.1702 (1.1632) | 1.2171 (1.2145) | .129 | .935 |

Imagine minus share: +.0001 (paired SE .0059) when nothing improved,
+.0119 (.0074) when the answer became useful, +.0060 (.0057) for
their equal mix. The mixed differences against paths and myopic
are +.0103 (.0072) and +.0081 (.0065).

It is easy to mistake a lucky payoff for a cheap experiment. With
no improvement, Imagine paid **29.7 more times per 640 trips** than
Share. At a known price of .2 each, that costs .0093 per trip. To
remove luck in uncontrollable payoffs, start with the expected free
return of 1.2, subtract .2 per purchase and add the realized number of
successful replies over chance on actually bought informative trials,
both divided by 640. This is [evaluation only](../development/eval/scripts/quiet_cost.py):
the first choice precedes that trip's random draws. Policies still
act on their own realized histories.

On this check, Imagine minus Share is -.0093 (.0036) if nothing changes
and +.0088 (.0049) if it does. They cancel in the equal mix: **-.0002
(.0036)**. The extra exploration itself is real; a general payoff
advantage is not established. Do not promote the inconsistent preview.

Next: can the learner maintain uncertainty about the **difference**
a paid answer would make to its next choice, separately from
uncertainty about the base payoff? Require both benefits on quiet
improvements and costs in their unchanged twins. Keep the two-task
memory challenge as an independent guard against forgetting.

```sh
python -m eval.scripts.revision_contrast --read results/revision/contrast.csv
python -m eval.scripts.revision_quiet --read results/revision/quiet.csv
python -m eval.scripts.revision_contrast --workers 2 --save /tmp/fresh-contrast.csv
python -m eval.scripts.revision_quiet --workers 3 --save /tmp/fresh-quiet.csv
```
