# When would trying this change a later choice?

## Start here

Use [SeasonAgent](../development/research/season_agent.py) for the next
research comparison, **not** as a replacement for the installed agent.
It keeps the earlier event memory, estimates what testing a neglected
action might teach, and can revise the meaning of an event. It learns
from real consequences only. The binary candidate questions, renewal
rates and one-step planning horizon are supplied. It neither invents
its own representation nor knows whether an unseen change took place.

From `development/`, the interface is the ordinary observation loop:

```python
from research.season_agent import SeasonAgent

agent = SeasonAgent(3, seed=7)
action = agent.step((1, 0, 1, 0.5))  # three bits; initial reward unknown
print(action)
observed = (0, 1, 1, 1)             # next three bits and the actual payoff
agent.learn(observed)
next_action = agent.step(observed)
print(agent.last_decision.explain())
```

[One uninterrupted life](#one-animal-two-independent-changes) is the
main test. [A one-action intervention](#intervention-result) isolates
the timing of a trial in the earlier version. [Memory controls](#memory-controls-result)
separate retaining the cue from a timing trick. [Matched draws](#matched-immediate-draw)
change how immediate uncertainty drives action. The prices and
conditions of the success matter: [a smaller upside](#what-if-probing-pays-less)
and [a repeat-count ablation](#is-the-frequency-estimate-itself-necessary)
challenge the interpretation. Saved results can be read in seconds;
`--workers` commands rerun a simulation, not new independent evidence.

## The failure and the new action rule

The [earlier event controller](REVISION.md#original-mixed-life-with-the-new-event-memory)
could hold a cue while doing another job. But if only a neglected
alternative improves, its incumbent can go on paying as before.
Waiting for the incumbent to disappoint may never work. Trying more
often can solve that problem and lose money everywhere else.

[ReturnAgent](../development/research/return_agent.py) is a research
alternative, not the installed controller. Same step/learn interface,
two actions, binary sensors and reward. No reminder, task ID, deadline
or hints about the answer. Only one real action supplies each update.

1. Replace the ordinary (no context beyond this scene) explanation's
   common change date with independent rate distributions. Each uses
   eight points inside (0, 1), equally weighted at first. Condition the
   chosen rate on the outcome. On each local visit, mix .02 of the prior
   back into each rate distribution. An untried rate can drift without
   requiring the chosen rate to change. Its expected reward is not
   credited as an actual win. The path and event explanations are
   unchanged. They still compete to predict observations before updates.
2. **If the ordinary explanation is right**, what could today's test
   teach? At a given mean rate p and variance v, the new mean just after
   a win would be p + v/p and after a loss p - v/(1-p). This follows by
   weighting possible rates by their probabilities of that outcome.
   Hold the existing responses on arrival fixed, taking means, not
   draws. The total on this action is immediate payoff plus its best
   expected response, an affine function of p. Only the tested rate
   changes in this thought experiment.
3. Compute the value of responding to this evidence on a future
   return: expected better of the two totals *after* observing it,
   minus the better total *before*. If neither outcome could change
   the preference, that value is zero even for an uncertain rate.
   A test of the current favorite can have value too.
4. Multiply by the ordinary explanation's current weight and by this
   scene's discounted count of past appearances. Each real decision
   multiplies an older appearance's weight by .98. This estimates
   useful future repetitions by recent traffic. It ranges from zero
   at first sight to at most 49 even if the scene never changes.
   Add this credit to the existing planner's score, not to the reward,
   then take one action. A hypothetical inquiry changes nothing.

This is an estimate, **not** a Bayesian solution of the continuing
problem. A later visit may have different history, the model can change,
and many later observations can quickly devalue this one. Multiplying
a single use by an estimated number of repeats can overstate its value.
The model does not value learning an event rule itself. Probes that
would need several favorable outcomes before changing the preference
can be worth zero by construction.

### Development choices

Excluded pilots tried several renewal and reuse scales, one versus
several hypothetical samples, and applying a bonus to every prediction
rather than the ordinary case. On a small strong-reversal and silent-
improvement screen we chose independent .02 renewal, a single transparent
update and a maximum 49 effective repeats. The new comparison below
uses fresh tapes, not the pilot outcomes. The task family is familiar.

## Does one test help on a return?

Use the [matched fork](../development/eval/scripts/revision_probe.py):
48 fresh histories in each family, a random 72 to 120 training decisions,
then 48 more. Each continuation starts at the same trained state and
the same random generator within policy and family. Reuse random coins
across policies. Confirm that choices are identical between twins until
there is an observable difference. No look at the unchosen outcome.

In the key pair the incumbent pays with probability .65 and the
alternative .35. In one twin these persist; in the other only the
alternative improves to .95. Compare actual post-fork reward, primarily
the paired equal-weight average over these two possible continuations,
as well as each separately. Equal weighting is an evaluation choice,
not supplied to the model. Also report the .65/.35 reversal, .80/.20
stable, reversed, and reversed for just five steps. Use standard errors
over histories, not over the many decisions within one history.

Compare the previous event actor (**share**), same new rate distributions
without trial credit (**off**), discounted Thompson sampling with .95
retention (**Thompson**), a direct draw from exactly the new drifting
rates (**draw**), the same direct estimates with a one-trial value but
no event memory or forward planner (**local**), and the complete
candidate (**return**). Simple local rules are especially appropriate
in this experiment. Nothing about the constant scene itself asks for
memory of an event.

### First result: the trial helps, the full actor is not the best

[Saved forks](../development/results/return/fork.csv). Better-action
fractions over the post-fork window. The balanced column is **earned
reward per action**, averaging the two .65 incumbent twins only.

| Actor | .80 stable | Reversed | Brief | .65 stable | Weak reversal | Silent | Balanced reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| Share | .992 | .808 | .852 | .944 | .471 | .263 | .680 |
| Off | .991 | .816 | .855 | .898 | .532 | .437 | .695 |
| Thompson | .921 | .702 | .804 | .832 | .615 | .714 | .729 |
| Draw | .897 | .770 | .782 | .761 | .637 | .744 | .724 |
| Local | .965 | .841 | .888 | .865 | .681 | .760 | .736 |
| Return | .981 | .831 | .859 | .858 | .613 | .626 | .716 |

Against Share, Return gained .1059 per action when the neglected
alternative improved and lost .0330 without a change. The equal mix
gained .0365 (paired SE .0071). Against Off it gained .0215 (.0076):
the new rate model alone cannot account for this difference.
The equal mix lost to Thompson (-.0124, .0056), Draw (-.0076, .0066)
and especially Local (-.0197, .0062). The rule for pricing a trial
deserves a closer look. Extra machinery in the planner may be hurting
it, or the actor may be discounting the right evidence too much.

In the separate decision trace at visit 11, the old scores without
credit favor action 0 by .079. Under the ordinary explanation a loss
on action 1 would leave its total at .588, but a win could raise it
to .959, beating .766 for action 0. Trial value .0528 per repeat,
ordinary weight .259, expected repeats 8.96: credit .1224 for action 1,
zero for action 0. The preference reverses before seeing a real outcome.

```sh
# From development/
python -m eval.scripts.return_fork --example 0
python -m eval.scripts.return_fork --read results/return/fork.csv
python -m eval.scripts.return_fork --workers 4 --save /tmp/fresh-returns.csv
```

## Do simultaneous jobs still work?

Replay the exposed [two-job histories](REVISION.md#useful-work-between-cue-and-choice-result).
One persistent actor each, no resets: each of 320 rounds has an event,
one to four useful choices and a delayed response. The immediate
preference reverses once and the cue changes meaning twice, without
announcement. Reuse earlier records for paths, share and the informed
control which knows the roles. Run off and return on the same tapes after
an excluded timing pilot. Compare total actually earned, all immediate
and delayed choices, the first 48 after the immediate change, the first
24 after each cue change, and the final 32 per cue phase. A loss here
is not redeemed by a good result in one stationary scene.

### Two simultaneous jobs: result

[Sixteen complete lives](../development/results/return/stress.csv).
Total is reward per real decision. Other columns are fractions correct.

| Actor | Total | Immediate | Early | Delayed | Early | Late |
|---|---:|---:|---:|---:|---:|---:|
| Share | .6998 | .9664 | .6172 | .8164 | .3685 | .9857 |
| Off | .6992 | .9628 | .6237 | .8152 | .3711 | .9805 |
| Return | .6961 | .9615 | .6693 | .8078 | .3828 | .9681 |
| Role-informed | .7138 | .9734 | .8411 | .8863 | .3320 | 1.0000 |

Not a clean pass. The event ability is still visible and the first
decisions after a switch are somewhat better. But the loss to Share
is -.0036 per action (SE .0013; 3 wins, 1 tie), and -.0031 (.0011)
to Off. Gains on the immediate fork do not justify promotion.

```sh
python -m eval.scripts.return_stress --read results/return/stress.csv
python -m eval.scripts.return_stress --workers 4 --save /tmp/fresh-interval.csv
```

## Did taking a trial **now** help?

The fork compares whole policies. It does not show the value of any
specific trial. In a separate diagnostic, train Return on .65 vs .35,
then fork to the unchanged world or improve the alternative to .95.
Look for its **first** choice of the alternative in the next 24 visits.
Before that choice, both worlds must have exactly the same history.
Keep all cases, including no attempt or an attempt that did not need
trial credit. The primary subset consists of attempts where removing
only the trial credit at that decision would strictly favor the incumbent.

Copy the entire state and random generator at that decision. In each
world either take the actual trial or defer it: enforce the incumbent
for this one step, then release the controller. In either case learn only
the action really taken within that branch. Match payoff coins for the
next 24 visits. Measure immediate difference, later difference and total
over the 25 choices; average paired differences by history. This does
not measure taking the trial versus never taking it: the deferred actor
may come back very soon. It is an evaluation intervention, not an
extra opportunity for the deployed learner.

### Intervention result

[128 fresh histories](../development/results/return/now.csv). In 33
the alternative went untried for 24 steps. In 46, its first trial did
not require a strict credit-induced reversal. In the remaining **49**
the base scores favored the incumbent, but credit tipped the decision.
The following are differences on these same 49, not all 128.
The units are total rewards, **not** rewards per step.

| Take now minus defer once | Immediate | Following 24 | All 25 |
|---|---:|---:|---:|
| Unchanged | -.388 | +.327 | -.061 (SE .194) |
| Alternative improved | +.245 | +1.592 | +1.837 (SE .241) |

The later advantage in the improved world (+1.592, SE .262) does
not include the immediate reward. This is evidence that timing the
trial can matter beyond its own payoff. It does **not** show the
credit amount was calibrated or that waiting is always bad. The
deferred learner tried the alternative within four choices in 30/49
cases (counted in the unchanged world). This intervention measures
the effect of timing, not which internal update caused the gain.
Other attempts also helped when the alternative improved
(+1.152 over 25 steps). The two reasons label selected, not randomly
assigned, groups: do not infer a difference between them.

```sh
python -m eval.scripts.return_now --example 2
python -m eval.scripts.return_now --read results/return/now.csv
python -m eval.scripts.return_now --workers 3 --save /tmp/fresh-now.csv
```

## Can the same event acquire a new meaning?

The loss on the uninterrupted test is small, but the early delayed
failures are not. One observation can challenge the interpretation
of the remembered event, not just the value of the exact response
chosen. Try an old idea in a different place: the uncertain **start
date** now describes a possible change in each event rule.

[SeasonAgent](../development/research/season_agent.py) replaces the
discounted four-cell counts for each question and each sharing context.
Its trial valuation, direct predictor, planner and sensory stream
are untouched. For each possible period, estimate four independent
rates: both actions at each of the two remembered values. A period
can start fresh with probability .02 per available reading. Weight
old and fresh alternatives by their pre-outcome probabilities of the
actual observation. Normalize the two largest masses; all other
possible dates are lost. Every entry shares this uncertainty about
age, not a payoff. A missing reading supplies no observation.
[An enumeration check](../development/tests/test_return_season.py)
compares untruncated predictions with every segmentation on a small
example.

This is not a built-in reversal. If a once trusted prediction on
one action fails repeatedly, the old experience against the other
one can lose authority. No fictitious successes are attributed to it.
The question itself is retained. The whole memory is not reset.

Excluded design pilots compared complementary-action counts,
strong-surprise restarts with or without a challenger, and two vs
three retained periods. Two periods were the simpler promising
candidate. Other small pilots on direct choices found that preferring
the ordinary hypothesis more strongly or paying the whole trial
credit could help in that specific world. Do not select among them
by repeatedly consulting the original 48 tapes.

First reuse the 16 exposed two-job histories, comparing against both
Share and Return. Report both early and late behavior. Follow with
new trajectories containing an actual hidden improvement, not only
a conventional direct reversal.

### Two-job retest with shared ages

[Same exposed histories](../development/results/return/season.csv).
Season earned .7110 per action, ahead of Return (+.0148, SE .0013)
and Share (+.0112, .0011) in all 16 cases. The control explicitly
given the roles and cue earned .7138 (difference -.0029, .0038).
The late result did not have to fall to pay for a faster reversal.

| Actor | Immediate | Early | Delayed | Early after remap | Late delayed |
|---|---:|---:|---:|---:|---:|
| Share | .9664 | .6172 | .8164 | .3685 | .9857 |
| Return | .9615 | .6693 | .8078 | .3828 | .9681 |
| Season | .9698 | .7396 | .8822 | .6771 | .9909 |

The Return-to-Season difference isolates changing the event tables,
not the value of trial credit. None of these 16 histories is new.

```sh
python -m eval.scripts.return_season --read results/return/season.csv
python -m eval.scripts.return_season --workers 4 --save /tmp/fresh-ages.csv
```

## One animal, two independent changes

[Fresh combined test](../development/eval/scripts/return_together.py).
The delayed task is still a brief unknown cue and two hidden remappings,
with real work on each intervening visit. Keep those remappings identical
across twins. Now the immediate best action keeps paying .65; the other
starts at .35. Once between rounds 136 and 184, independently of the
remappings, improve the other action to .95 in one twin only. Neither
the change nor the favored action is observable by name. No role labels
or resets for the research actors.

After an excluded timing pilot, use 16 fresh histories, each with
320 rounds. Clone the same warmed agent and RNG for each pair. Require
identical choices until a real payoff differs. Report lifetime earned
reward per action, with paired differences averaged equally across
the worlds; also report just the post-fork immediate choices and the
separate delayed choices. Use the same event-memory revision with
trial credit disabled (**Off**) for the ablation; it differs from
Off in the earlier two-job table, which still used discounted events.
Thompson uses one discounted learner per scene. Informed uses a
discounted learner with the real cue and its timing, and a pooled
Thompson sampler told exactly when the immediate task is active.
It knows no preference, payoff probability or change date.

### Fresh combined result

[Sixteen new pairs](../development/results/return/together.csv).
Return per actual action, and fractions correct. The immediate columns
are after the hidden fork only. Delayed accuracy includes all choices;
early means the first 24 after each of the two remappings.

| Twin | Actor | Reward | Immediate | First 48 | Delayed | Early | Late |
|---|---|---:|---:|---:|---:|---:|---:|
| Steady | Share | .6285 | .9844 | .9961 | .8359 | .4010 | .9792 |
| | Off | .6365 | .9935 | .9974 | .8811 | .6615 | .9870 |
| | Thompson | .5550 | .8409 | .8555 | .5072 | .4961 | .5085 |
| | Informed | .6145 | .8409 | .8086 | .8916 | .3815 | .9993 |
| | Season | .6314 | .9658 | .9622 | .8822 | .6302 | .9863 |
| Better | Share | .6570 | .3229 | .0443 | .8371 | .4036 | .9805 |
| | Off | .6607 | .2859 | .0299 | .8779 | .6471 | .9870 |
| | Thompson | .6332 | .8281 | .4518 | .5006 | .5091 | .4974 |
| | Informed | .6961 | .8712 | .6836 | .8916 | .3815 | .9993 |
| | Season | .6854 | .6474 | .1471 | .8740 | .6159 | .9805 |

Equal-mix lifetime reward per decision:

- Season minus Share: +.0156 (paired SE .0030), **15/16** wins.
  Share is the previous research actor, not the installed controller.
- Season minus Off: +.0098 (.0029), 13/16 wins. Trial credit mattered:
  it cost .0051 (.0014) per action without an improvement but gained
  .0247 (.0057) with it. Off has the same new event memory.
- Season minus Thompson: +.0642 (.0027), 16/16 wins. The simple sampler
  is better at finding the new immediate option but has no cue memory.
- Season minus Informed: +.0031 (.0031), 9/16 wins. The informed
  combination remains ahead in the improved world. No overall edge
  over this combination is established.

The immediate discovery lag matters. Over the first 48 post-fork
decisions with an actual improvement, Season was right just **14.7%**
of the time. This mechanism still has a weak reason to give up a
satisfactory habit. Do not equate late proficiency with fast discovery.

```sh
python -m eval.scripts.return_together --read results/return/together.csv
python -m eval.scripts.return_together --workers 4 --save /tmp/fresh-together.csv
```

### Original one-scene forks with the same new controller

[Recheck](../development/results/return/revisit.csv), same 48 histories.
This is a retention check, not another 48 unseen cases. With the new
event tables, the share of good choices after the silent improvement
is .673 vs .379 without trial credit. In its unchanged twin the figures
are .869 and .924. Reward differences per action against no trial credit
are +.0942 (SE .0169) and -.0195 (.0070), respectively. The equal mix
gains .0373 (.0075). Against the previous-cycle Share actor it gains
.0475 (.0073). Against Thompson the estimate is now -.0013 (.0072),
not a clear advantage. Local is still ahead by .0087 (.0051).
On the strong reversal Season chose correctly .829, vs .808 for Share
and .702 for Thompson.

```sh
python -m eval.scripts.return_revisit --read results/return/revisit.csv
python -m eval.scripts.return_revisit --workers 2 --save /tmp/fresh-revisit.csv
```

## Does it still pay for an answer?

A simple delayed-credit foil came from a separate design pass:
why model the next response at all if one can just credit two rewards
to the first decision? Give [Total](../development/eval/scripts/return_price.py)
the exact two-step boundaries. It learns the frequencies of sums
0, 1, 2 at each first scene/action. Discount counts by .95 on local
visits, add half a count per category, sample one distribution per
action and maximize the sampled expected sum. For the second action
choose the higher smoothed win rate by second scene, first action and
first outcome. It knows no dates, prices or useful contexts.

Return to the [earlier 24 pairs](REVISION.md#fresh-silent-opportunities-result).
Each trip offers an answer for .2 in expected immediate reward. In the
unchanged world it never helps; in the other it can become useful in
one scene. Run Season and Total. Reuse earlier controls. Report actual
reward over the whole 640 trips and the same price-adjusted check.

### Price result

[Original 24 pairs](../development/results/return/price.csv).
Reward per trip, with the late purchase fraction in parentheses.

| Policy | Never useful | Becomes useful |
|---|---:|---:|
| Previous Share | 1.1701 (.068) | 1.2052 (.778) |
| Myopic | 1.1852 (.014) | 1.1859 (.015) |
| Total | 1.1388 (.302) | 1.1870 (.778) |
| Season | 1.1729 (.100) | 1.2081 (.845) |

Season outperformed this particular Total foil (+.0276 per trip, SE
.0056, equal mix). That foil bought too often without useful answers.
This is not evidence against other forms of delayed credit. The clearer
answer is **no demonstrated net gain** over either Share (+.0029,
.0047) or Myopic (+.0049, .0056) in realized reward. In the unchanged
case Season made 101.2 purchases on average, compared with 88.1 for
Share and 65.2 for Myopic. The secondary price-adjusted difference
against Share over both worlds was -.0023 (.0034).

```sh
python -m eval.scripts.return_price --read results/return/price.csv
python -m eval.scripts.return_price --workers 3 --save /tmp/fresh-price.csv
```

## Check the memory claim separately

On the steady-immediate twins of the combined trial, the cue still
changes meaning twice. Compare the same Season controller retaining
only the **last** step in its event registers. Also keep full memory
but replace the delayed answer by an independent bit on each round.
These are different checks: losing to the full actor indicates a cost
of the shorter memory here; chance on independent targets guards
against inference from the timing or accidental target leakage.

### Memory controls: result

[Sixteen controls](../development/results/return/ablate.csv).
Season made .8822 correct delayed choices. Retaining only the last
frame gave .4920, a difference of .3902 (paired SE .0077; all 16
histories favored the persistent registers). With the original
memory but independent targets the figure was .4941. This supports
using an earlier event, not learning the language of candidate
questions itself. The target is constructed to be expressible in
that language.

```sh
python -m eval.scripts.return_ablate --read results/return/ablate.csv
python -m eval.scripts.return_ablate --workers 3 --save /tmp/fresh-ablations.csv
```

## Were there more trials or better use of them?

A further readout from the combined steady/better twins. Across
those two equally weighted worlds, always picking the incumbent
earns .65 per immediate opportunity after the fork. Any schedule
blind to improvement has the same expectation: the alternative
pays .35 or .95 with equal probability. Even matching the total
number of alternative choices across a pair, then allocating them
blindly across its two halves, gives .65 in expectation.

Let b and s be the fractions of alternative choices in the improved
and steady worlds. The payoff advantage from allocation is therefore
.15 times (b - s). This uses the evaluator's probabilities on actual
chosen actions, not extra feedback. On 16 pairs, this diagnostic
advantage is .0920 (SE .0097) for Season, .0419 (.0101) for Off,
.0461 (.0118) for Share and .1003 (.0015) for Thompson. It tests
adaptation **to** evidence, not optimal timing of the first probe.

Indeed Season made no attempt at all within the first 48 post-fork
immediate opportunities in 9/16 improved lives, vs 14/16 for Off,
13/16 for Share and 0/16 for Thompson. There is often no opportunity
to learn that the alternative got better. To separate the choice
of acting rule from the rest of the machinery, compare against
sampling the very same current rate beliefs in the same event model.

### Matched immediate draw

[DrawNow](../development/research/draw_agent.py) replaces, rather
than supplements, trial credit. It samples the ordinary explanation
with its current weight. If chosen, draw each action's rate from the
very same eight-point distributions. Otherwise use the conditional
mean of all the other predictors. The source is shared across actions
and the overall expected immediate estimates are unchanged. Keep the
existing next-response planner and memory updates. This is not a
sample from a full joint posterior on histories. The actor now consumes
different random draws and can collect different experience.

[Same 16 pairs](../development/results/return/draw.csv), reusing the
earlier records for the other actors. Sample failed to try the
alternative in the first 48 opportunities in just **2/16**, instead
of 9/16 for Season. Trying at least once did not ensure persistence:
the fraction of better choices in those first 48 was .1055 vs .1471.
Across all post-fork choices with an improvement it reached .6602
vs .6474. Its estimated advantage over a blind allocation was .0932
(SE .0049), similar to Season. But its delayed accuracy fell from
.8822/.8740 to .8414/.8404 (steady/better). On total reward per
action Sample lost to Season by .0085 (.0038, 12/16 losses). It did
not clearly beat Off (+.0013, .0034). Earlier probing by itself
does not settle which rule is preferable.

```sh
python -m eval.scripts.return_draw --read results/return/draw.csv
python -m eval.scripts.return_draw --workers 3 --save /tmp/fresh-acting-rule.csv
```

## What if probing pays less?

The .95 alternative makes the benefit of switching **as large** as the
penalty for trying in the unchanged world. Repeat the combined test
on **16 new pairs** with .80 instead of .95, leaving the incumbent at
.65 and the unaltered alternative at .35. The possible gain has
halved; a blind balanced probe now loses .075 per attempt. Keep the
same actor settings and compare Season with Off, Sample, Thompson
and Informed. Again use equal-weight realized lifetime reward per
action as the main comparison, then inspect each world separately.

### Smaller upside: result

[Sixteen new mild pairs](../development/results/return/mild.csv).
Accuracy after the improvement, delayed accuracy in the same lives,
and difference in lifetime reward per decision against Season.
Positive differences favor Season. Parentheses are paired SE.

| Actor | Immediate | First 48 | Delayed | Season minus actor, equal mix |
|---|---:|---:|---:|---:|
| Off | .2475 | .0234 | .8867 | +.0028 (.0023) |
| Sample | .3896 | .0768 | .8709 | +.0066 (.0025) |
| Thompson | .6763 | .4049 | .5008 | +.0690 (.0023) |
| Informed | .7077 | .4805 | .8887 | +.0074 (.0018) |
| Season | .3407 | .0638 | .8873 | 0 |

No clear reward advantage over Off here. Season tried the alternative
in **all** improved lives in both comparisons, but not within 48
opportunities in 11/16 mild cases. Count zero values of `direct` and
`first`, respectively, in the `season,better` rows. Late discovery
matters more than permanent refusal on these tapes. Informed again
won in the improved world (+.0061, SE .0026); its deficit in the
unchanged world (-.0209, .0018) drove Season's equal-mix gain.
These are different histories from the .95 test, not a paired
estimate of the effect of changing one parameter.

An equal mix is not neutral. In the .95 test Season's advantage over
Off at a fraction q of improved lives is approximately
`-.0051 * (1-q) + .0247 * q`, holding the policies and conditional
histories fixed. At q = .10 the observed advantage changes sign
(-.0021 per decision); the empirical crossing is near .17. That is
a sensitivity calculation, not an estimated change rate or an
operating threshold. No such crossing is supported by the weaker,
uncertain differences on the mild test.

```sh
python -m eval.scripts.return_mild --read results/return/mild.csv
python -m eval.scripts.return_mild --workers 4 --save /tmp/fresh-mild.csv
```

## Is the frequency estimate itself necessary?

Ablating trial credit does **not** isolate the specific estimate of
useful repeats. Compare with [EveryStep](../development/eval/scripts/return_scale.py):
keep the same planner, beliefs, trial formula, .98 discount and warmup,
but count **every** elapsed decision as a past appearance of the current
scene. This is equivalent in a single unchanging scene and maximizes
the effective recurrence on mixed lives. Use the same exposed pairs
from the .95 combined comparison and reuse the records for Off and
Season. The alternative is deliberately simple, not a tuned optimum.
If it ties or wins, do not claim that recognizing recent traffic was
needed. Even a loss could be a difference in overall credit scale.

### Global clock: result

[EveryStep](../development/results/return/scale.csv), combined
with the saved [reference pairs](../development/results/return/together.csv).
EveryStep was right on .8179 of immediate choices after the improvement,
vs .6474 with local counts. It skipped trying the alternative for
48 opportunities in 5/16 histories, vs 9/16. The gain has a price:
without improvement immediate accuracy was .9499 rather than .9658.
Delayed accuracy with the global clock was .8639/.8666 (steady/better)
vs .8822/.8740 locally.

In lifetime reward per decision, **local minus global** was +.0070
(SE .0023) without improvement and -.0092 (.0054) with it. The equal
mixture gave -.0011 (.0033; local won 9/16). No overall advantage
for the frequency estimate is demonstrated, even though trial credit
itself helped relative to no credit on the same strong-change test.

`--example 0` takes the first strict disagreement on the actual Season
prefix. After 58 real outcomes the current scene has occurred just
five times. Its discounted count is 2.78 instead of 33.82. A win on
action 0 could raise its ordinary value from .856 to 1.168, above .954
for action 1. At .250 ordinary weight the local credit is .041; using
all steps gives .495. With everything else frozen, the score for 0
would rise from 1.007 to 1.462, passing 1.037 for 1. The real actor
chose 1. That is a counterfactual on a **single offer**, not a claim
that two independently behaving policies still share a history.

```sh
python -m eval.scripts.return_scale --example 0
python -m eval.scripts.return_scale --read results/return/scale.csv
python -m eval.scripts.return_scale --workers 4 --save /tmp/fresh-global.csv
```

## Decision

Keep Season as an experimental reference. Retain the no-credit,
sampled and global-clock controls. Do not promote the mechanism
on the strength of the equal mixture. A brief cue can be retained
and its interpretation revised, but the actor has no independent
estimate of how long a new payoff will persist or how often a
change is likely. It can miss valuable opportunities for a long time.

Next, vary **return frequency and persistence independently**. Ask
whether a learner can predict how many times the present evidence
will still help, rather than count how many times it visited the
scene. Distinguish paying for the first trial from using its result.
For the latter measure the choices following a trial, not only the
payoff of the trial itself. A clock that merely makes more attempts
must remain a competitor.
