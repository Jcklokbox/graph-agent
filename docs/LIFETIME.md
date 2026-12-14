# How long is a reward still informative?

## Start here

From `development/`, supply the anonymous bits and **the previous
reward**. The first neutral input is not counted as experience.

```python
from research.life_agent import SeparateAgent

animal = SeparateAgent(3, seed=7)
choice = animal.step((1, 0, 1, 0.5))
next_input = (0, 1, 1, 1)  # next frame and the outcome of that choice
animal.learn(next_input)
choice = animal.step(next_input)
print(animal.last_decision.explain())  # before the new outcome
```

[Life](../development/research/life_agent.py) asks how long a rate
will last. Separate asks that question for each action. [Follow](../development/research/follow_agent.py)
also asks what waiting one more observation would buy, using a single
common clock estimate. These are competing research actors, not a
sequence of layers to install.

## The distinction

A place can be visited frequently even when a useful discovery there
expires quickly. Equally, a rarely visited place can be just as we left
it. The [previous comparison](RETURN.md#global-clock-result) gave no
clear overall preference between counting visits to this place and
counting every elapsed decision when pricing a trial.

[LifeAgent](../development/research/life_agent.py) is an alternative
to the earlier SeasonAgent, not a component of the installed package.
Keep the same observation loop, event memory, planner and two actions.
Replace the ordinary reward law, which competes against path and
event explanations, with a small comparison of clocks.

* For one clock, each action's unknown success rate can independently
  be replaced by a new draw from the eight-point prior. A visit clock
  allows this once on a return to the same scene. A step clock allows
  it once per elapsed decision. If the observed time gap is g, the
  probability that a rate survived is 1-h or (1-h)^g, respectively.
  The candidate h values are .004, .02 and .10, spaced around the
  previous .02. Clocks start equally weighted; their language and
  spacing are supplied, not learned.
* Predict the current rate by mixing each old distribution with its
  prior according to survival. Weight each clock by the probability
  it assigned to the **one real outcome on the chosen action**.
  Only that action receives outcome evidence. Both can become
  uncertain. Evidence about which clock to trust is shared between
  the two actions here, not between scenes.
* For every clock also carry one count. On the next encounter multiply
  it by survival; after a real observation add one. Before adding,
  average these counts using clock weights. Cap at 49 as before.
  This is the discounted number of past visits whose evidence might
  still apply. It estimates equally useful future visits only if
  traffic and the change process remain similar.
* Use the marginal rate distribution in the same one-outcome
  [trial calculation](RETURN.md#the-failure-and-the-new-action-rule).
  Multiply trial value by this count and by the current ordinary
  probability. The resulting score is not a forecast of earned reward.
  When considering a hypothetical response, read the current snapshot,
  not a fabricated next observation. In particular we do not advance
  the elapsed clock for hypothetical replies.

The filter is a finite conditional model, not an exact solution to
the decision problem. In pricing an observation we hold the rival
rate and continuation fixed: information about a shared clock might
in fact affect both rates. We do not account for later opportunities
to collect the same evidence. The inferred clock type is assumed fixed
within a scene. A large clock weight is not a calibrated probability
that the world was built like this model.

[Tests](../development/tests/test_lifetime.py) sum explicit renewal
histories, check the single-clock reduction to the old law, compare
the two kinds of count by hand, confirm that identical unit gaps
carry no evidence about clock type and check that forecasts neither
age nor mutate the learner.

## First separate prediction from control

If intervals and volatility vary together, a learner can win without
using the right reason. Start with two processes matched in **average
one-gap persistence** but not in whether elapsed time matters.
Vary gaps independently of actions, payoffs and the identity of the
better choice. Give only a single randomly preassigned action and its
outcome per observation. Do not select test data using this model's
own choices. Also include stable noisy payoffs. A context-specific
decay rate selected in hindsight is a useful optimistic reference,
not an online competitor. Then test a real, uninterrupted acting agent.

### Fixed observations: protocol

[Prediction test](../development/eval/scripts/life_predict.py).
64 new histories per condition, 384 visits each. Discard the first
128 from scoring, not from learning. Each group of eight gaps is a
new permutation of 1, 1, 1, 1, 1, 3, 7, 17. On every visit a fair
coin independently selects the observed action. In two conditions
it pays with probability .90 when favored and .10 otherwise. Redraw
the favored action uniformly with probability .025 per elapsed step
or with a constant probability per visit equal to the **average**
probability of at least one such redraw across these eight gaps.
Thus the expected adjacent change frequency is matched. In the
third, keep the same favored action and use .65/.35. All three have
expected average success .50 under the random schedule. This is
not the agent's assumed generative model: the two actions have
opposing payoffs and always change together if either does.

Score the squared error of the probability of the one observed outcome
before learning it. Compare with identical actions and rewards but
intervals permuted independently, fixed .02 visit and step laws,
and .95 per-visit decay on counts with half a prior win and loss.
Also let an optimistic comparison choose the best count discount
**after** each scored history, from both clocks with decay 0, .005,
.02, .05, .10 or .25. The latter is not available in deployment.
Report the visit-clock weight, estimated uses and predicted survival
at gaps one and 17 on the same posteriors. Survival refers to no rate
redraw under the model, not to accuracy or realized reward.

### Fixed observations: result

[64 paired histories per process](../development/results/life/predict.csv).
Smaller squared prediction error is better. The last three columns use
the learned model, not the simulator. The two survival estimates ask
about different gaps on the same history.

| World | Learned | Scrambled | Visit .02 | Step .02 | Fade .95 | Hindsight | Visit mass | Uses | Survive 1 / 17 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| By step | .1658 | .1696 | .1798 | .1649 | .2103 | .1679 | .177 | 13.45 | .965 / .733 |
| By visit | .1666 | .1669 | .1736 | .1677 | .2024 | .1683 | .723 | 16.29 | .932 / .865 |
| Noisy, stable | .2339 | .2338 | .2398 | .2529 | .2366 | .2288 | .902 | 48.61 | .993 / .978 |

All 64 paired histories assigned more average weight to a visit clock
when changes occurred per visit instead of per elapsed step (mean
difference .546, paired SE .030). Scrambling intervals while preserving
every action and outcome hurt in the step world (+.0038, .0004) but
not convincingly in the visit or stable worlds. A known fixed step
law still did slightly better in the step world. The optimistic decay
comparison did slightly better in the stable world. The high visit
weight there is not a discovery of a visit clock: there is no change
at all, and the available slowest candidate ages less on visits.

This tests the ordinary **predictor**, not the benefit of buying
evidence. It does not show that the full actor uses a calibrated
number of future observations.

```sh
# From development/
python -m eval.scripts.life_predict --read results/life/predict.csv
python -m eval.scripts.life_predict --workers 3 --save /tmp/fresh-intervals.csv
```

## Retention under simultaneous work

[Replay](../development/eval/scripts/life_replay.py) the same two
sets of 16 pairs as [the previous study](RETURN.md#one-animal-two-independent-changes).
An old cue changes meaning twice. One to four other decisions have
real immediate value between cue and answer. In each pair the incumbent
keeps paying .65; the other action either stays at .35 or improves
to .95 (first set) or .80 (second). All these tapes are exposed.

Use the saved records for Season, its global-clock variant Every on
the first set, Thompson and the role-informed combination. Run Life
and the very same new predictor with no trial credit (None) or with
all elapsed decisions counted at .98 (All). This last contrast
keeps the predictor fixed and tests the actual use of the clock
for trial valuation. Compare lifetime reward per decision equally
averaged over the two worlds, then each separately. Examine immediate
choices after the fork and delayed choices over the entire life.

### Retention result

[16 exposed pairs per change size](../development/results/life/replay.csv).
Immediate accuracy after a silent improvement (and over its first
48 opportunities); delayed accuracy over that same entire life.
The final column is Life's lifetime reward advantage per decision,
equally weighting the two possible continuations. Parentheses there
are paired standard errors, not additional data.

| New rate | Actor | Immediate (early) | Delayed | Life minus actor |
|---|---|---:|---:|---:|
| .95 | Season | .647 (.147) | .874 | +.0000 (.0029) |
| | Every | .818 (.264) | .867 | -.0010 (.0033) |
| | None | .364 (.086) | .880 | +.0094 (.0032) |
| | All | .644 (.120) | .882 | +.0011 (.0030) |
| | Life | .627 (.122) | .880 | 0 |
| .80 | Season | .341 (.064) | .887 | +.0012 (.0016) |
| | None | .181 (.016) | .884 | +.0049 (.0016) |
| | All | .345 (.029) | .874 | +.0063 (.0028) |
| | Life | .459 (.099) | .887 | 0 |

No convincing overall win over the previous Season on either set.
Even at .80 the immediate gain came with a small cost in the steady
world (-.0014, SE .0017). For Life versus None the changes in reward
were -.0025/+.0212 on the .95 steady/improved pair and -.0008/+.0105
on the .80 pair. Paying for trials still helps on this mixture.
Relative to counting **every** elapsed step with the same predictor,
the gain is suggestive only on the mild set (9 wins and one tie).
Do not upgrade it to a general claim about the best clock.

```sh
python -m eval.scripts.life_replay --read results/life/replay.csv
python -m eval.scripts.life_replay --workers 4 --save /tmp/fresh-replay.csv
```

## One learner, four revisiting conditions

[Meadow](../development/eval/scripts/life_meadow.py) uses 16 new lives
of 320 rounds. A hidden permutation and inversion encode everything
as three anonymous bits. Keep the two unannounced changes in the meaning
of an early cue. At the final response of each round pay .85 for the
right answer or .15 otherwise. In between, present one to four real
decisions. Use four sites instead of two interchangeable frames:

* Two frequent sites each receive 3/8 of these opportunities in
  expectation. Two rare ones each receive 1/8.
* At one site of each frequency redraw a hidden state with probability
  .10 on a visit. At the other site redraw it with probability .025
  per elapsed action, including actions elsewhere. A redraw selects
  high or low with equal probability. In contrast to the fixed-data
  check, average change probabilities are **not** equated here.
* At each site one randomly assigned action always pays .60. The other
  pays .90 when high and .30 when low. The incumbent never reveals a
  change. The actor sees no site labels, time gaps from the simulator,
  role labels, hidden state, unchosen payoffs or change announcements.

An external reader can evaluate only the choice made at each step.
The primary comparison is actual lifetime reward per decision, with
paired differences and standard errors over lives. Also measure direct
accuracy and the fraction of alternative choices; include the delayed
accuracy and the first 24 answers after each remapping. On a given
site with n visits, H high visits, A alternative choices and J of them
in high states, `.60 * (J - H*A/n) / n` is the expected advantage per
visit over randomly reallocating the same number of alternative choices
within this trace. The simulator knows those rates. This diagnostic is
**not** an estimate of a counterfactual learning policy; reallocation
could change subsequent learning.

Keep the old Season and Every, the new Life, None and All, and a
matched immediate Sample with Life's rate distributions in place
of trial credit. Direct is independent discounted Thompson sampling
per scene. Informed uses that same rule at each direct site and is
given the actual cue and answer opportunities, but not the mapping
or any changes. Its cue rule discounts counts by .95. The other actors
each get one uninterrupted stream, without a task switch or reset.

### Meadow result

[16 lives](../development/results/life/meadow.csv). Reward includes
**all** steps. Direct accuracy, alternative share and allocation
only concern the four sites. Delayed accuracy is over all 320
answers, early accuracy over 24 per change in meaning.

| Actor | Reward | Direct | Alternative | Allocation | Delayed | Early |
|---|---:|---:|---:|---:|---:|---:|
| Direct | .5788 | .6056 | .5406 | .0260 | .5047 | .4831 |
| Informed | .6402 | .6120 | .5314 | .0263 | .8857 | .3424 |
| Season | .6442 | .6281 | .4421 | .0312 | .8797 | .6706 |
| Every | .6495 | .6619 | .5104 | .0414 | .8893 | .6784 |
| Sample | .6379 | .6070 | .5069 | .0264 | .8711 | .6823 |
| None | .6416 | .6167 | .4046 | .0297 | .8826 | .7031 |
| All | .6449 | .6330 | .5714 | .0349 | .8863 | .7044 |
| Life | .6465 | .6290 | .5161 | .0334 | .8887 | .7018 |
| Separate | .6510 | .6722 | .5223 | .0446 | .8891 | .6888 |

The original target Life beats Sample (+.0086 reward, paired SE .0020)
but not convincingly Season (+.0022, .0032), Every (-.0030, .0023),
None (+.0048, .0033) or All (+.0016, .0020). At frequent sites it
estimates 18.84 uses for step aging and 28.53 for visit aging.
At rare sites these fall to 8.94 and 14.98. That is a difference
in the learned estimates, not evidence they maximized reward.

Separate is an interesting secondary contrast. It beats Life by
.0045 (.0022, 10 wins and 2 ties) with almost the same fraction
of alternatives. Its timing relative to high states looks better,
not simply its willingness to try. It beats Every by only .0015
(.0021). This is why a new comparison with fresh lives is needed.

```sh
python -m eval.scripts.life_meadow --read results/life/meadow.csv
python -m eval.scripts.life_meadow --workers 4 --save /tmp/fresh-meadow.csv
```

## Do both actions really have the same clock?

The first filter lets a constant incumbent argue that an untried
option is also stable. This is a strong assumption in any experiment
with silent changes. Instead, [SeparateAgent](../development/research/life_agent.py)
keeps the same conditional rate tables but learns **two** vectors
of clock weights per site. Both rate distributions age on each
encounter. Only the chosen action supplies evidence about its own
clock. Both actions still use the same history of visit times.
The two trial credits now use the corresponding useful counts.

A small excluded design pilot compared independent, pooled and
model-averaged clocks, with and without a stationary alternative.
Test the simplest direct change: leave the original six hypotheses
alone and separate their weights. This avoids making a noise-free
or permanently static world a privileged explanation.

### Reward interference: protocol

[Matched histories](../development/eval/scripts/life_private.py).
For each of 48 fresh histories a random schedule assigns the target
action with probability .50 or .15. It pays .90 when high and .30
otherwise. The hidden state is redrawn uniformly at the same two
rates as the first predictor check, with gaps now sampled independently
from the same multiset. The other action either has the opposite
payoff or stays at .60. All single-action marginals are .60.
**Only the other action's outcomes differ** within each pair. A
well-estimated changing rate should not become more stable merely
because an unrelated action pays predictably.

Score squared probability errors on the 256 visits after the first
128, for all chosen outcomes and separately for the preassigned
target observations. Compare useful counts before each outcome.
These are tests of the predictor alone; the live agent never receives
a schedule of prescribed actions.

Include Separate in the fresh meadow experiment above before scoring
any of its lives. Life remains the primary target. For Separate also
record the mean useful count assigned to the constant action and to
the changing action, labeled by the evaluator **after** choice.
A different count is not evidence that the extra trials paid off.

### Reward interference: result

[48 matched histories per condition](../development/results/life/private.csv).
The table holds the entire target history fixed and varies only
observations of the other action. Entries show the difference in
target prediction error (common minus separate; paired SE) and the
mean use estimate for the target when the other action is stable.

| Clock | Probe share | Both move | Other stable | Shared uses / separate |
|---|---:|---:|---:|---:|
| Step | .50 | -.0004 (.0006) | +.0036 (.0006) | 38.57 / 21.54 |
| Step | .15 | -.0005 (.0014) | +.0107 (.0017) | 48.09 / 29.43 |
| Visit | .50 | -.0002 (.0003) | +.0028 (.0007) | 39.68 / 22.82 |
| Visit | .15 | +.0005 (.0011) | +.0045 (.0017) | 48.17 / 31.48 |

The stable incumbent did make common clocks overtrust the alternative
relative to independent estimates. In particular with .15 probe
share and step aging, changing only the incumbent made the common
count rise from 16.36 to 48.09. The separate target stayed at 29.43,
not necessarily the true lifetime. Separation is not systematically
better when both move. A smaller amount of direct evidence can be
a real disadvantage of separation, even if it avoids this interference.

```sh
python -m eval.scripts.life_private --read results/life/private.csv
python -m eval.scripts.life_private --workers 2 --save /tmp/fresh-weights.csv
```

## One more paid observation may still be available

Estimating usable repeats does not say how many of them still require
today's evidence. [FollowAgent](../development/research/follow_agent.py)
changes a decision calculation, not the sensory stream or the clock.
It uses Life's common estimate n of useful future visits.

Hold the two independent ordinary rate distributions and the reply
models fixed except for conditioning on the outcomes in the calculation.
Write v for the two values now, B for their maximum, and g for the two
expected improvements in B after one real observation. The preceding
rule gives an observation on action i a gross value of `n*g[i]`.
That compares with committing immediately in the absence of the datum.

If on the first future visit one can earn a payoff **and** use that
outcome before committing, the best value over n visits becomes
`n*B + C`, where for n at least one:

```text
C = max over j of (v[j] - B + (n-1)*g[j])
gross value of observing i now = n*g[i] + E[C after i] - C
```

For n at most one, C is zero. This subtracts the value of the *same*
opportunity without today's result. The correction can be negative;
the gross value cannot, since the decision-maker can ignore a datum.
The ordinary weight still scales it. The cost of the current action
still appears in the actual choice. There is no second update today.

This is exact for that frozen, independent, one-extra-observation
calculation, **not** the full learner. In particular n is a fractional
estimate rather than a known horizon, the two rates can be coupled
by the shared clock, and later visitors can keep learning.
[Tests](../development/tests/test_life_follow.py) independently enumerate
all observation branches and exhibit the converse case: one win would
not reverse the preference, but can make a second trial worth its cost.

In `--example 0`, after 22 outcomes, ignoring the next opportunity
would score the actions 1.021 and .971. The option already available
is worth .577 under the ordinary model. Its expected change is -.467
after trying action 0 and -.042 after action 1. At .237 ordinary
weight this changes the scores to .911 and .961. Follow chooses 1
before seeing the result. The counterfactual concerns a frozen offer,
not a retrained alternative history.

Recheck the [48 old one-scene forks](RETURN.md#does-one-test-help-on-a-return)
with Separate, Life and Follow. Reuse earlier records for Season, a
discounted Thompson sampler and the strong Local trial rule. Primary
comparison: paired reward per action over the 48 post-fork choices,
weighting the .65 steady and silent-improvement worlds equally.

### One-scene result

[48 exposed forks](../development/results/life/follow.csv). The first
two columns are rewards, not the fraction of correct choices. Both
worlds start with .65 versus .35. Then either nothing changes or the
alternative silently improves to .95. The third column is the fraction
choosing the new favorite following that improvement.

| Actor | Stable | Silent | Choose new | Follow minus actor, balanced (SE) |
|---|---:|---:|---:|---:|
| Season | .6020 | .8524 | .673 | -.0193 (.0071) |
| Thompson | .5924 | .8646 | .714 | -.0206 (.0067) |
| Local | .5977 | .8741 | .760 | -.0280 (.0076) |
| Separate | .6128 | .8168 | .553 | -.0069 (.0084) |
| Life | .6215 | .7804 | .445 | +.0069 (.0084) |
| Follow | .6111 | .8047 | .535 | 0 |

No clear benefit from planning one further observation over Life;
a stable-world cost (-.0104, SE .0053) offsets part of a possible
gain after improvement (+.0243, .0189). Follow loses to simpler
policies. On these unit gaps there is no information distinguishing
the two kinds of clock: only the renewal rates can differ. The
learned actors do well in stability but are slow to rediscover an
alternative after an apparently uneventful history. This counterexample
also applies to Separate. Keep Follow as a falsifiable alternative,
not a new default.

```sh
python -m eval.scripts.life_follow --example 0
python -m eval.scripts.life_follow --read results/life/follow.csv
python -m eval.scripts.life_follow --workers 3 --save /tmp/fresh-follow.csv
```

## New lives after seeing the meadow result

[Confirmation](../development/eval/scripts/life_confirm.py).
Choose Separate after seeing the first meadow lives; do **not** reuse
them as confirmation. Freeze all parameters and use 16 new paired lives
from the same generator (start 2561000). The pilot at 2560000 is
excluded. Primary outcome: Separate minus Life in total realized
reward per decision, paired by life. Compare with the strongest
previous simple duration rule, Every. To isolate how the new clocks
are *used*, also keep Separate's forecasts and set its trial credit
to zero (No-value), or count every elapsed action at .98 instead
(All-value). Check direct accuracy and retention of the old cue
as diagnostics, not substitutes for reward.

### Inspect a decision before seeing the payoff

In `life_confirm --example 0`, decision 25, 24 actions have elapsed
but there were only two previous visits here. With the very same
predictions, crediting 18.83 returns raises action 1's score from
1.139 to 1.351 and makes it win. Separate credits 1.62, reaching
only 1.157, and picks action 0 (1.185).

Decision 64 isolates something different. The two estimates are
2.747 and 2.396. Using their average for both actions gives scores
1.17589 and 1.18131. Using the individual estimates gives 1.17907
and 1.17889, enough to flip the choice to 0 by a very small margin.
This **only** substitutes the credit counts on one frozen offer.
It does not refit a shared clock, sample a different future response
or claim that this particular switch paid off. The [matched-offer
test](../development/tests/test_life_confirm.py) also compares the
entire offers of the no-value, all-value and separate agents after
receiving identical observations.

```sh
python -m eval.scripts.life_confirm --example 0
python -m eval.scripts.life_confirm --read results/life/confirm.csv
python -m eval.scripts.life_confirm --workers 4 --save /tmp/fresh-confirm.csv
```

### Fresh comparison result

[16 new paired lives](../development/results/life/confirm.csv).
One uninterrupted actor per policy per life. The final column is
Separate minus each control in actual reward per decision (paired SE).
Alternative share includes use of the alternative after discovery:
it is not a count of exploratory choices.

| Actor | Reward | Direct | Alternative | Allocation | Delayed | Early | Difference (SE) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Every | .6424 | .6703 | .5444 | .0433 | .8787 | .6354 | +.0016 (.0028) |
| Life | .6405 | .6640 | .5719 | .0411 | .8654 | .6029 | +.0034 (.0019) |
| No-value | .6405 | .6505 | .4470 | .0338 | .8783 | .6042 | +.0034 (.0023) |
| All-value | .6431 | .6619 | .6140 | .0425 | .8781 | .6341 | +.0008 (.0027) |
| Separate | .6439 | .6729 | .5573 | .0461 | .8725 | .5964 | 0 |

The primary contrast is positive again (10/16 wins) but small.
The first direct accuracy gap shrank from .043 to .009. There is
no clear gain in total reward over Every or even over All-value,
which uses exactly the same predictor but ignores the learned
counts in pricing a trial. Separate selects the alternative less
often than All-value (-.057, SE .018) and more often than No-value
(+.110, .023). Compared with No-value the allocation diagnostic
improves by .0123 (.0047), not evidence of a net reward win.
Near the two cue changes Separate actually trails Every and
All-value on average; retention of the task does not mean unchanged
recovery speed.

The rare step-aged site gets a shorter useful count for the changing
action (10.53) than the rare visit-aged site (14.46). This order
**reverses** at the frequent sites (18.58 versus 16.71). Do not
transfer the matched prediction result to every closed-loop site:
actions, observations and time gaps are now selected differently,
and there is no guarantee of identifying the right clock.

## Decision and boundary

Keep the installed agent unchanged. These are small, binary,
two-action experiments. We supplied a clock vocabulary, a prior, and
a cap. Neither a clock weight nor the discounted count is a reliable
label of an external mechanism. The actor never receives the actual
hidden state, the clock label or the payoff of a rejected alternative.

The next distinction I would test is **a change caused by what the
agent does**, rather than a clock that runs independently of it.
Do rates persist for a given elapsed time or number of visits, or
does choosing an action itself deplete the resource? A learner that
often chooses a particular action can make these histories nearly
indistinguishable. Compare predictions under matched histories where
the number of visits and elapsed time agree but use differs. Then,
in a live comparison, price the immediate benefit against what the
action changes for a later return. A prediction gain alone cannot
justify handing it control.
