# What did my last action here leave behind?

## Scope

[EffectAgent](../development/research/effect_agent.py) is a research
alternative, not the installed Agent. The world still supplies only
anonymous binary observations and the payoff of the action actually
chosen. We supply a question, not an action label: **if I change
my choice now, could it change which rewards are available the next
time I come back?**

Keep the earlier path model, competing event memories, changes of
cue meaning, and the two-step planner. Replace the ordinary rate
model and its trial rule. [Separate](LIFETIME.md) remains a control.
Do not add another bonus on top of it.

## Decision in brief

* **Keep the distinction, not a new default.** The action and gap
  comparison passes the [matched experiment](../development/results/effects/cross.csv).
  In [uninterrupted lives](../development/results/effects/mixed.csv)
  local continuation beats its removal by .0231 reward per step,
  but conditioning only on the previous action is competitive.
* [Exact playback](../development/results/effects/shadow.csv)
  is indistinguishable as long as behavior stays synchronized.
  Once choices vary, a predictive contrast separates in 48/48
  pairs. This does not identify a causal effect in an arbitrary
  environment or show that the actor deliberately runs experiments.
* [OutcomeAgent](../development/research/outcome_agent.py) can group
  attempts by what happened. It cannot represent a joint event
  and time effect. Its recurrent calculation does not outperform
  a single-return plan on the second mixed panel. It also loses
  much of the ability to discover a silently improved action.
* [RenewAgent](../development/research/renew_agent.py) does not
  reliably recover that ability. None of the three variants
  should replace the existing agent on this evidence.

To see an actual choice change, run
`python -m eval.scripts.effect_mixed --example 0` from `development/`.
Decision 307 is reported before the real payoff. Each table below
uses whole paired histories as its units; SE denotes their standard
error, not a bound for untested worlds.

## Inspecting a decision

From `development/`:

```python
from research.outcome_agent import OutcomeAgent

actor = OutcomeAgent(3, seed=7)
frame = (0, 1, 0)
obs = (*frame, 0.5)
for reward in (1, 0, 0, 1, 1, 0):
    action = actor.step(obs)
    # A real environment would give the next frame and the outcome
    # of this action. This short example stays in one place.
    obs = (*frame, reward)
    actor.learn(obs)
print(actor.local_evidence(frame))
action = actor.step(obs)
print(actor.last_decision.explain())  # before receiving the next outcome
```

`local_evidence(frame)` only reads the fitted counts. With EffectAgent,
it displays wins/trials for both previous actions at each gap bin, so
a missing comparison appears as 0/0, not as measured zero success.
With OutcomeAgent each grouping summarizes **the same data** differently:
do not add the denominators between groupings. Counts exclude the first
local visit (no predecessor) and all priors. The displayed probabilities
of competing models are conditional on this restricted vocabulary.

## One fitted local system

For each current action at each exact frame, [Effects](../development/research/effects.py)
compares four ways of grouping its outcomes:

* No local history.
* Previous action at this frame, even after intervening work elsewhere.
* Elapsed decisions since the last visit: 1, 2–3, 4–7, ..., 128+.
* Both previous action and elapsed group.

Each cell starts with half a win and half a loss. Each explanation
has equal prior mass. Multiply by the probability assigned to the
chosen outcome **before** incorporating it. The first visit has no
predecessor: it seeds the comparison and its payoff is still learned
by the other predictors. No observations of the other action are
invented. The groups are a bounded vocabulary, not a discovery of
new variables or a guarantee of causal interpretation.

For an acting draw, sample the local explanation with its current
weight against the other path/event explanations. If local, draw
one grouping per current action and one rate per cell. Keep a shared
cell identical throughout that plan; independent samples in its
place would invent an effect. Otherwise use the conditional mean of
the remaining explanations and no local adjustment. As before, only
the two-step reply model may sample the next response. Hypothetical
responses read the frozen snapshot, not an extra time step or reward.

## Why an apparently worse action might be worth taking

Suppose action 0 pays .45 after 0 and .95 after 1. Action 1 pays .25
either way. Action 0 looks better now in **both** states, but always
taking it earns .45 per visit, whereas alternating earns .60. No sign
or direction of this effect is built into the agent.

For a fixed local model, let `r[s,a,g]` be the success rate for
action a after previous local action s and gap group g. On the next
visit the state is today's action. Assume gaps are independent of
action and drawn from observed frequencies. Observe the actual gap
before choosing on each visit. With relative value of state 0 set to
zero, write d for that of state 1. Subtract the average-reward
equations to get

```text
V(s,d) = average over g of max(r[s,0,g], r[s,1,g] + d)
d      = V(1,d) - V(0,d)
```

The residual (right side minus d) is nonincreasing, with opposite
weak signs at -1 and 1. Solve by bisection. No effect means d=0.
Use centered offsets -d/2 and d/2 for the two actions. The example
above gives d=.35. This is a relative continuation value, **not** a
reward for choosing an unfamiliar action.

The calculation is exact for that frozen, recurring two-state model.
Adding its centered difference to the existing planner is approximate:
there may be no return, actions may change visit times, other predictors
can also refer to the future, and a learner changes its mind.
[Tests](../development/tests/test_effects.py) enumerate stationary
policies including absorbing classes, permute action labels, check
the likelihood calculation and compare complete frozen offers before
and after switching off the local continuation term.

## Prediction first: a deliberately unidentifiable prefix

[Crossed experiment](../development/eval/scripts/effect_cross.py).
Use a random action on each visit. Pick a hidden designation of one
action as the target; the other pays .50. The target pays .90 when
rich and .30 otherwise. Start with one common visit. Then use the
same preassigned actions, gaps and payoff uniforms across five worlds:

* **Use**: rich after the other action, poor after the target.
* **Gap**: rich after a long gap, poor after a short one.
* **Replay**: as in Use but with an independent, prerecorded fair
  action sequence rather than this learner's choices.
* **Warm**: rich after the target instead of after the alternative.
* **Both**: reverse the direction of the action effect between short
  and long gaps. Neither variable alone is sufficient.

First 96 returns: gaps are 3 after the target and 7 otherwise.
**Use and Gap produce exactly the same observations.** On the next
96, select gaps independently and uniformly. Fit only the ordinary
predictor, not a closed-loop actor. At each boundary read its target
forecast for every combination of previous action and gap, holding
the posterior fixed. The evaluator knows the interventional rate table;
the agent does not. Calculate mean squared error over those four
probabilities. The expected target rate for Replay is .60, averaging
over independent donor actions. Measure the effect of replacing prior
target use with the other action, the effect of a longer gap and the
change in the first contrast from short to long.

Use 64 schedules (excluded pilot start 2700000). Compare with the
four fixed forms fitted on the **same** observations, including the
full conditional table. This is not a test of whether the agent can
choose to disambiguate events on its own.

### Result: matched predictions

[64 paired histories](../development/results/effects/cross.csv).
While the schedule confounded the two sources, both explanations
produced **identical** forecasts on every pair. In particular both
the choice and gap contrasts averaged .284 in Use and Gap; neither
could be interpreted as the causal effect. Once crossed:

| World | Choice | Gap | Interaction | MSE | Full table MSE |
|---|---:|---:|---:|---:|---:|
| Use | .5819 | .0040 | .0212 | .0040 | .0074 |
| Gap | .0022 | .5812 | .0022 | .0039 | .0071 |
| Replay | .0007 | -.0041 | .0093 | .0033 | .0112 |
| Warm | -.5823 | -.0046 | .0086 | .0035 | .0068 |
| Both | .0109 | -.0118 | 1.1636 | .0084 | .0081 |

The difference in the choice contrast, Use minus Gap, is +.5797
(paired SE .0099, 64/64 positive). A positive contrast means the
target pays better after the alternative, not a higher reward now.
The truth is +.60 for Use, -.60 for Warm and zero for the other
three averaged over gaps. The true interaction is +1.20 for Both.

Weight the five mechanisms equally and this mixture reduces squared
error relative to fitting the full table by .0035 (paired SE .0003).
A privileged predictor told the right feature in advance can still
win. Most importantly, the interventions that broke the ambiguity
were supplied by the experimenter. A good fit is not a strategy.

```sh
# From development/
python -m eval.scripts.effect_cross --read results/effects/cross.csv
python -m eval.scripts.effect_cross --workers 2 --save /tmp/fresh-cross.csv
```

## Acting with no cue memory: isolate the calculation first

[Local component experiment](../development/eval/scripts/effect_local.py).
32 new schedules of 192 visits (excluded pilot start 2810000),
each with randomized action orientation, the same independent gap
sequence of 3 or 7, and common uniforms for rewards across policies.
The model sees the elapsed time and its own payoff only. This is a
**component** with the correct local state supplied, not a result
for the full hidden-task agent.

Use, Gap, Warm and Both have the same definitions as above but
the target now pays .45 or .95, the alternative .25. The first
visit is a neutral coin flip. Immediate expected reward always
favors the target. For Yoked, another real local Carry learner
runs in Use with the same gaps but independent random seed and
uniforms. Replay its previous choices instead of this actor's.
The donor can generate a serial pattern; exploiting such structure
is not evidence that the recipient changes it.

Cost adds a case where considering just one further return can be
wrong. After the target, target/alternative pay .35/.30. After the
alternative they pay .95/.45. With known rates one extra return
gives the alternative an apparent advantage of .95-.35=.60. Taking
it even after the alternative locks in .45. Alternating actually
earns .625 per visit, and the relative future advantage is .325.

* Habit and Timer draw immediate rates from separate counts given
  the last local action/outcome or the elapsed group since last
  trying each action.
* Choice and Joint use the same return calculation, but always split
  on the last action alone, or on both action and absence.
* Now, Next and Carry have identical evidence and draw mechanisms.
  Now ignores the continuation, Next adds the difference between
  the maxima on one more visit, Carry uses the fitted long-run
  difference. No forced training schedule here.

Score actual payoff from the first decision. Equal-weight worlds
per seed, pair by whole history. Primary comparison: Carry versus
Now. Next, Choice and Joint challenge the need for the extra work;
examine Cost separately, and check if Carry also pays needlessly
in Yoked.

### Local result

[32 schedules](../development/results/effects/local.csv), actual
reward per visit. Same six worlds in the same order as in the log.

| Actor | Use | Gap | Yoked | Warm | Both | Cost | Equal mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Habit | .4961 | .6564 | .6374 | .9062 | .6553 | .5024 | .6423 |
| Timer | .4924 | .6449 | .6100 | .8568 | .6489 | .4910 | .6240 |
| Choice | .5742 | .6315 | .6112 | .9027 | .6403 | .6064 | .6611 |
| Joint | .5687 | .6392 | .6012 | .9136 | .6439 | .5822 | .6581 |
| Now | .4893 | .6685 | .6462 | .9157 | .6714 | .4992 | .6484 |
| Next | .5485 | .6595 | .6359 | .9225 | .6598 | .5636 | .6650 |
| Carry | .5728 | .6566 | .6278 | .9108 | .6574 | .5936 | .6698 |

Carry minus Now is +.0215 (paired SE .0031) overall, +.0835 (.0076)
in Use and +.0944 (.0120) in Cost. It is **negative in the other
four worlds**, including -.0184 (.0054) in Yoked. A decision to
change a future outcome incurs real costs when the effect is absent.
In Use, Carry chooses the alternative .465 of the time vs .167 for
Now and reverses a strict immediate preference on .283 of all visits.
In Yoked those figures are .106, .069 and .057. There is selectivity,
not immunity to independent processes.

The aggregate advantage over Next is only +.0048 (.0019), and fixing
the previous-choice form actually beats Carry in Cost by .0129 (.0050).
The agent did not invent the right questions; it incurred the cost of
having to decide which applied. The average depends on how often each
world occurs.

```sh
python -m eval.scripts.effect_local --read results/effects/local.csv
python -m eval.scripts.effect_local --workers 3 --save /tmp/fresh-local.csv
```

## One acting agent with two simultaneous jobs

[Mixed lives](../development/eval/scripts/effect_mixed.py). Fix 16
fresh schedules, 320 rounds each, prior to scoring. Exclude the
separate engineering pilot (start 2910000). A permutation and
inversion map the whole task to three anonymous bits. An early cue
predicts the correct response, its meaning changing twice without
announcement. Between cue and response there are one to four real
site decisions (sampled without replacement each round). The sites
are Use, Gap, Yoked and Cost. Long now means at least eight elapsed
decisions. Use an independent donor on the same visit times at Yoked.
Each site has its own randomly designated target action. Each
outcome is binary. The cue pays .50 on either choice, and the final
answer pays .85 when correct, .15 otherwise.

Previous is Separate from the prior cycle. The new comparisons
Choice, Now, Next and Carry have the same event, motion and reply
machinery; only Choice fixes the grouping, and only the continuation
calculation differs among Now, Next and Carry. Informed has separate
local Carry specialists, knows when and how to read the cue and when
the answer matters, but must learn its changing interpretation.
Use one uninterrupted agent per policy and history except for this
privileged reference. No imposed trials, sign labels, state or
action names reach the agents.

Primary: **actual reward per decision**, Carry minus Now paired
by whole life. Also report against Previous, Choice, Next and
Informed. Distinguish the four sites and measure cue answers over
all rounds and over the first 24 after each switch. The simulator
can also evaluate expected site reward given the choices actually
made. A different history of outcomes could change the choices;
that diagnostic is not a second controlled run.

### Mixed result and an actual decision

[16 independent lives](../development/results/effects/mixed.csv).
Reward per decision includes all work since birth. The four named
columns are actual payoffs per visit. Answer and Early are fractions
correct, not payoffs.

| Agent | Reward | Answer | Early | Use | Gap | Yoked | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Informed | .6133 | .8939 | .3568 | .5764 | .5856 | .6095 | .6023 |
| Previous | .5810 | .8783 | .6263 | .4843 | .5885 | .6254 | .4623 |
| Choice | .6080 | .8482 | .5677 | .5637 | .5992 | .6390 | .5884 |
| Now | .5875 | .8680 | .6419 | .4851 | .5976 | .6472 | .4866 |
| Next | .6054 | .8713 | .6159 | .5509 | .5960 | .6372 | .5564 |
| Carry | .6106 | .8738 | .6458 | .5552 | .5925 | .6445 | .5838 |

Carry minus Now is +.0231 (paired SE .0034; 15/16 wins). Most
of the gain is on Use (+.0701, .0091) and Cost (+.0972, .0183).
It does not beat Now at Gap or Yoked. A strict preference is
reversed by the new term on .239 and .228 of Use and Cost choices,
but just .041 and .027 at Gap and Yoked. The target's mean weight
on previous-choice explanations in those four cases is .885,
.955, .211 and .335. That is predictive selectivity, not a
calibrated probability of causation.

Carry beats Previous by .0296 (.0027; 16/16) with a small observed
difference in answer accuracy (-.0045, .0078). It beats Next by
.0052 (.0015; 13 wins and one tie) but does **not** clearly beat
Choice (+.0025, .0028) or the role-informed reference (-.0027,
.0018). The overall exposure does not isolate a unique need for
the clock comparison.

In `--example 0`, decision 307 at (0,1,0) is the first strict
reversal after 40 visits to a site. Action 0 still looks better
now (.314 vs .258) and with the ordinary two-step planner (1.077
vs 1.025). In the sampled local model, arriving next time after 1
rather than 0 is worth .327. The centered scores become .914 and
1.189. The actor chooses 1. Only the evaluator labels this site Cost.
A score is not a forecast of the actual reward.

```sh
python -m eval.scripts.effect_mixed --example 0
python -m eval.scripts.effect_mixed --read results/effects/mixed.csv
python -m eval.scripts.effect_mixed --workers 4 --save /tmp/fresh-mixed.csv
```

## Beyond taking turns: a costly, lasting switch

[Trap](../development/eval/scripts/effect_trap.py). An independent,
goal-only critique suggested testing whether the learner can pay once
and **then persist**, not just alternate. On a fixed gap of three,
use the following target matrix, in A/B order:

| Previous | choose A | choose B |
|---|---:|---:|
| A | .60 | .70 |
| B | .00 | .40 |

Start in B. Even two exact payoffs favor staying for now:
.40+.40 > .00+.70. Alternating earns .35. But paying zero once,
then repeating A, gives .60 thereafter. The stationary A reference
over the next 48 choices is .5875; this is not a finite-horizon
oracle with knowledge of the last choice.

Use the local component in 48 independent paired schedules, with
two mirrored action assignments per schedule. No role, cost label or
horizon is supplied. Include Cycle (the earlier Cost matrix) and
Flat (.60/.40 after either action). For each assignment compare
starting immediately after the first neutral B and starting after
64 balanced observations of each pair. The balanced schedule runs
A,A,B,B from B, so each policy inherits exactly the same evidence.
Neither phase scores the supplied observations as earned reward.
Score all 48 subsequent actual choices with fresh uniforms, actions
setting their own next states. No replay of earlier outcomes.

Primary test: after balanced exposure, sampled Carry versus actual
Next in Trap. Require a gain of at least .05 per decision and
within .04 of the stationary A reference under both action labels.
Also compare with continuations using mean estimates rather than
draws. Report cold starts regardless of outcome. The pilot start
3030000 is excluded.

Two intentionally simple controls matter here. Repeat chooses the
higher posterior mean of the two self-transition rates. Cycles uses
the same draw as Carry, then chooses the best of repeating 0,
repeating 1, and alternating. With only one gap these are the
three simple cycles. For unique optima they suffice for a two-state
deterministic transition; the general solver has no special advantage
here. This is a test of the **scope of the behavior**, not a claim
that numerical bisection is needed for a fixed gap.

### Costly switch result

[48 schedules with mirrored labels](../development/results/effects/trap.csv).
Each number averages mirrors before comparing whole histories.
Return includes the price of leaving B.

| Rule | Cold Trap | Trained Trap | Switch first | A fraction | Trained Cycle | Trained Flat |
|---|---:|---:|---:|---:|---:|---:|
| Alternate | .3511 | .3511 | 1 | .5000 | .6311 | .5004 |
| Repeat | .4750 | .5951 | 1 | 1 | .4384 | .6081 |
| Cycles | .4366 | .5694 | .9479 | .9486 | .6350 | .6003 |
| Now | .4132 | .3932 | 0 | 0 | .4826 | .6057 |
| Next | .4557 | .5349 | .3542 | .7303 | .5438 | .6016 |
| Carry | .4366 | .5694 | .9479 | .9486 | .6350 | .6003 |
| Mean-next | .4451 | .4418 | .1667 | .2812 | .5035 | .6081 |
| Mean-carry | .4271 | .5951 | 1 | 1 | .6311 | .6081 |

Switch first and A fraction are for trained Trap. Carry does switch
then persist, reaching .5712 and .5677 under the two labels, close
to the .5875 reference. **It misses the predeclared gain bar**:
+.0345 (SE .0064) over Next instead of .05. Without the supplied
prefix the difference reverses (-.0191, .0076). The much larger
+.1532 (.0140) with posterior means cannot replace the selected
test. Repeat is stronger on Trap and weak on Cycle. The three
simple cycles exactly match Carry here. This establishes behavior
beyond mandatory alternation, not a reason to require a more
complicated solver or assume the agent can learn it from scratch.

```sh
python -m eval.scripts.effect_trap --read results/effects/trap.csv
python -m eval.scripts.effect_trap --workers 2 --save /tmp/fresh-trap.csv
```

## Trying is not the same as succeeding

In an excluded diagnostic (four histories, start 3110000), a simple
immediate habit based on the previous local action **and payoff** beat
Carry on a site depleted only after successful use. The common action
condition throws that information away.

[OutcomeAgent](../development/research/outcome_agent.py) is an alternative
to EffectAgent, not a second local layer. Group the previous local
(action, payoff) pair into two classes. Enumerate all seven nonconstant
binary partitions of its four possible values, ignoring complements.
A constant and an elapsed-group-only model compete on the same
predictive likelihoods. One partition is shared by the current
actions, with independent rates in its cells. No named success event,
sign or privileged action is supplied. This is a trade: this version
does not jointly split by the event AND the time away.

In one sampled model let z(action,outcome) denote the chosen binary
partition. If action a pays with probability p in state s, then

```text
q[s,a] = (1-p)*z(a,0) + p*z(a,1)
```

is the probability of arriving next time in class 1. This is not
necessarily one simply because a was 1. The local offset between
actions is now `(q[s,1]-q[s,0])*d`. For a policy choosing i in
state 0 and j in state 1, subtract the two reward equations:

```text
d = (r[1,j]-r[0,i]) / (1 - q[1,j] + q[0,i])
```

Try at most four policies, skipping zero denominators. Accept one
only if both choices maximize `r[s,a]+q[s,a]*d`. The time-only and
constant alternatives have no controlled offset. [Tests](../development/tests/test_effect_marks.py)
check every partition and compare against stationary payoffs, including
the reduction to the preceding fixed-gap solver. The quoted value is
still conditional on a fitted model, not an observed counterfactual.

### Outcome experiment: which grouping really matters?

[Local test](../development/eval/scripts/effect_outcomes.py). Use
24 new schedules of 256 encounters, gaps 3 or 7, no assigned trials,
randomly relabel actions A and B. Exclude pilots at 3110000 and
3200000. The first outcome is a fair coin. In Spent, Mistake, Touch
and Gap, B pays .18. A pays .65 unless empty, then .05.

* Spent: empty after a successful A.
* Mistake: empty after an unsuccessful A.
* Touch: empty after any A.
* Gap: empty after a short absence, irrespective of action.
* Plant: A pays .40. B pays .95 after a successful A and .45 otherwise.
* Rain: same rates but B pays .95 after **any** previous success.

Habit and Pair-next count the full four possible previous pairs.
Pair-next also uses the chance of a success or failure to price the
best available action on one more return. Old is the earlier local
Carry. Limited is the new shared model restricted to constant,
previous action or gap. Now, Next and Mark use the new grouping
model with no continuation, one more visit, or recurring visits.

Compare actual reward equally weighting the six conditions,
primarily Mark minus Limited (extra distinctions), then versus
Old, Pair-next and the two matched horizons. Inspect the posterior
weight on the true grouping only as a diagnostic after training.
On a fixed gap of three, change just the previous outcome in a
query, keeping all fitted parameters fixed. Read the resulting
difference in the forecast of A, or B for Plant and Rain.

### Local outcome result

[24 fresh schedules](../development/results/effects/outcomes.csv).
Rows are actual rewards, including the first encounter and costs
of having to obtain observations.

| Policy | Spent | Mistake | Touch | Plant | Rain | Gap | Equal mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Habit | .4281 | .4689 | .3455 | .4932 | .8550 | .3175 | .4847 |
| Pair-next | .3945 | .4644 | .3436 | .4873 | .8512 | .3006 | .4736 |
| Old | .3955 | .3797 | .3802 | .4824 | .8438 | .3796 | .4769 |
| Limited | .3914 | .3809 | .3771 | .4738 | .8330 | .3896 | .4743 |
| Now | .4378 | .4580 | .3579 | .4793 | .8649 | .3841 | .4970 |
| Next | .4271 | .4761 | .3315 | .4987 | .8615 | .3882 | .4972 |
| Mark | .4372 | .4761 | .3750 | .5072 | .8649 | .3877 | .5080 |

Mark minus Limited is +.0337 (paired SE .0028) and Mark minus
the previous Carry is +.0311 (.0030) on this mixture. Mark also
beats Habit (+.0233, .0021), Pair-next (+.0344, .0024), Now
(+.0110, .0027) and Next (+.0108, .0022). There is no gain
over Now in Spent or Rain. The improved state prediction and the
value of acting on it are different questions.

In Spent, changing the last A outcome from failure to success
reduces A's predicted rate by .561 (truth .60); after B the same
change reduces it only .007. In Mistake the first sign reverses:
+.533 (truth +.60). In Touch it is -.004 and in Gap effectively
zero. Plant predicts +.491 after A and -.0004 after B for the rate
of B; Rain predicts +.374 and +.529. Truth is +.50 after either
action in Rain. The model's choices can leave it with less evidence
about events it rarely generates. These conditional queries do not
establish a causal effect of externally forcing a reward.

```sh
python -m eval.scripts.effect_outcomes --read results/effects/outcomes.csv
python -m eval.scripts.effect_outcomes --workers 2 --save /tmp/fresh-outcomes.csv
```

## Transfer to one uninterrupted actor

[Outcome lives](../development/eval/scripts/effect_dual.py). Six full
controllers, 16 new paired lives, excluded pilot start 3310000. Same
schedule family and two hidden cue remappings as the earlier mixed
study. Replace the four sites by Spent, Gap (long from eight elapsed
decisions), Plant and Rain. The previous outcome in a site's rule
means the last payoff **there**, not the one a decision ago. All agents
observe only the same three bits and their own real payoff.

Old is EffectAgent; Pair-next retains its path and event machinery
but draws rates conditioned directly on the preceding local pair,
allowing one future return. Limited, Now, Next and Mark repeat the
local ablations inside the same agent. Primary: actual lifetime reward
per decision, Mark minus Limited. Compare against Old and the stronger
direct-pair and short-plan alternatives; measure answer retention.
A local result does not guarantee a benefit in the complete actor.

### Outcome transfer result

[16 independent lives](../development/results/effects/dual.csv).

| Full actor | Reward / step | Spent | Gap | Plant | Rain | Answer |
|---|---:|---:|---:|---:|---:|---:|
| Old | .5418 | .3797 | .2925 | .4505 | .7692 | .8600 |
| Pair-next | .5470 | .3937 | .2351 | .4599 | .8340 | .8734 |
| Limited | .5478 | .3893 | .2834 | .4566 | .8049 | .8641 |
| Now | .5566 | .4229 | .2806 | .4592 | .8379 | .8645 |
| Next | .5571 | .4139 | .2819 | .4717 | .8387 | .8602 |
| Mark | .5531 | .4121 | .2730 | .4597 | .8371 | .8582 |

The richer grouping helps less in the complete actor: +.0053
(paired SE .0022, 13/16 positive) over Limited and +.0113
(.0040) over Old. Mark beats Pair-next on reward (+.0062,
.0019) but its delayed answer rate is 1.52 percentage points lower
(SE .83). **The longer plan does not transfer as a gain.** Mark
minus Now is -.0035 (.0029), and Mark minus Next -.0039 (.0022).
Use the short controls, not just the missing-feature ablation,
when deciding whether a mechanism is worth keeping.

```sh
python -m eval.scripts.effect_dual --read results/effects/dual.csv
python -m eval.scripts.effect_dual --example 0
```

## Do these agents keep an older skill?

[Retention](../development/eval/scripts/effect_retain.py). Replay
the 48 original single-frame [fork histories](../development/eval/scripts/return_fork.py)
for the full EffectAgent and OutcomeAgent, not the local components.
Use the exact archived controls from [cycle 3](../development/results/return/revisit.csv)
and [cycle 4](../development/results/life/follow.csv). Common outcomes
for the same choice at a given step; no cue or place changes. This
is a regression check on familiar cases, **not** fresh confirmation.
An initial 72 to 120 choices establish which option is better. The
next 48 choices follow six possible continuations. Compare preferred
fraction and realized reward under .65/.35 remaining unchanged
(Noisy) vs improving the .35 option alone to .95 (Silent), plus a
direct swap of .80/.20 (Reverse). Report the entire panel. A version
that improves with use-dependent resources but rarely checks an
ignored option here is not a general replacement.

### Retention result

[48 reused histories](../development/results/effects/retain.csv).
Preferred fraction after the fork:

| Policy | Noisy | Silent | Reverse | Weak |
|---|---:|---:|---:|---:|
| Simple local trial rule | .8650 | .7604 | .8411 | .6814 |
| Discounted Thompson | .8316 | .7140 | .7023 | .6146 |
| Season | .8689 | .6732 | .8290 | .6289 |
| Separate | .8950 | .5534 | .7791 | .5820 |
| Carry | .8997 | .3342 | .7522 | .4549 |
| Mark | .8976 | .2869 | .7209 | .4219 |

There is a large regression. The ignored option can improve silently
while its rival still pays as before. Mark minus the simple local
rule earns +.0187 (paired SE .0085) on Noisy but -.1411 (.0161) on
Silent, -.0612 (.0072) on their equal mixture. A stationary model
of effects does not preserve the earlier adaptive skill.

```sh
python -m eval.scripts.effect_retain --read results/effects/retain.csv
```

## Could a recording have produced exactly the same experience?

[Shadow experiment](../development/eval/scripts/effect_shadow.py).
This is a harder control than using an unrelated donor. Let the
local Carry actor itself choose 384 times in Use, an action-dependent
world (.45/.95 for A, .25 for B). Record the resulting availability
sequence. Hold the visit times and payoff uniforms fixed. Now play
back availability regardless of what the recipient chooses. The
recipient has **no control over future availability**. With the very
same private draws, however, every decision and reward must still
match. Check this programmatically.

After the 96th encounter fork the identical trained state. Give the
two copies a common fresh stream of private draws, independent of
the original recording. One acts in Use, one in playback. No action
or pause is assigned to break the tie: choices are the actor's and
gaps are still exogenous. An action can differ from the recording
even though the copies agree with each other. Verify that the two
copies cannot disagree with each other before some observed outcome
differs. This is variation from sampling, **not** deliberate design
of a discriminating experiment.

Over 48 new recordings (excluded pilot start 3510000), primarily
compare Carry's final fitted choice contrast (A after B minus A
after A, averaged over both gaps) between the two worlds. Report
earned reward in all 288 further visits and the last 96. Compare
with matched Now and Next; also fix the grouping to the previous
action (Choice) or to no history at all (Flat), retaining the
relevant counts from the common prefix. Flat need not pay to
discover an absence of control. Under playback the true causal
effect is zero but a previous action can remain predictive through
synchronization. A fitted contrast is not that causal effect.

### Shadow result

[48 recordings](../development/results/effects/shadow.csv). Same
private draws: all 384 decisions and rewards match in every pair.
Refreshing private draws after the common history: both copies of
Carry still agree on average for the first 11.83 observed outcomes,
then receive different evidence on every tape.

| Local learner | Use reward | Replay reward | Use contrast | Replay contrast |
|---|---:|---:|---:|---:|
| Flat | .4497 | .6827 | .0000 | .0000 |
| Choice | .5807 | .5713 | .5623 | .1508 |
| Now | .4682 | .6757 | .4809 | .2319 |
| Next | .5648 | .5783 | .5346 | .1386 |
| Carry | .5819 | .5912 | .5202 | .1203 |

Carry starts at the same .5293 contrast. The final Use minus Replay
gap is +.3999 (paired SE .0197), positive on all 48 recordings.
Its costly alternative is chosen on 47.2% vs 8.5% of the last 96
visits. This is behavioral differentiation from unassigned choices,
but a residual .1203 association persists under playback. Compared
to Now it gains .1137 (.0050) per visit in Use and loses .0845
(.0072) in Replay. The equal-weight net is +.0146 (.0038); at these
observed means it turns negative below a 43% share of Use.
Compared to Next the balanced gain is +.0150 (.0056). The actor
does not learn a general concept of intervention.

```sh
python -m eval.scripts.effect_shadow --read results/effects/shadow.csv
```

## One small substitution after the regression

[RenewAgent](../development/research/renew_agent.py) replaces just
the **constant** explanation of OutcomeAgent with one where
uncontrolled rates can change. Keep the same number of hypotheses,
same prior odds and same choice rule. No manager, alarm, extra vote
or trial bonus. Use the [cycle 3 rate model](../development/research/return_agent.py)
on its original eight-point grid. On each scored local visit either
rate has a fixed .02 probability of being redrawn, regardless of
which action was taken. Only the chosen payoff is observed. A
sampled uncontrolled model has zero continuation difference. Raw
counts still show the actual observations, not the widened prior.
Fixed uses the same discrete grid with redraw probability zero.

[Final challenge](../development/eval/scripts/effect_refresh.py).
12 new independent lives (pilot 3610000 excluded). One uninterrupted
actor faces Spent, Plant, Steady, Silent and two hidden remappings
of the delayed answer. As before each site's first observation is
a fair coin. Steady and Silent then pay .65 for the incumbent and
.35 for the alternative. At Silent only, the alternative starts
paying .95 **after 100 visits there**, without changing the other
action. Randomize site assignments and action orientation by life.
Nothing tells the actor which sites can be controlled.

Primary test: actual reward per decision on the whole life, Renew
minus Fixed. Secondary: how often the alternative is taken after
100 visits on each of Steady and Silent, reward at the two
controllable sites, and delayed answer accuracy. Compare also to
the continuous-prior Mark, Season and discounted Thompson. This
last control has no memory of the earlier cue. Better switching
alone is not enough to claim a better agent.

### Fresh mixed result

[12 paired lives](../development/results/effects/refresh.csv).
Steady and Silent columns show choosing the **alternative** after
visit 100. Lower is preferable on Steady and higher on Silent.

| Policy | Reward / step | Spent | Plant | Steady | Silent | Answer |
|---|---:|---:|---:|---:|---:|---:|
| Discounted Thompson | .5219 | .3854 | .4586 | .1773 | .7837 | .4997 |
| Season | .5748 | .3854 | .4511 | .0372 | .3814 | .8576 |
| Mark | .5830 | .4165 | .5014 | .0453 | .3332 | .8516 |
| Fixed grid | .5785 | .4178 | .4876 | .0466 | .1788 | .8581 |
| Renew | .5794 | .4280 | .4885 | .0868 | .3194 | .8432 |

No convincing gain in total reward: +.0010 (paired SE .0027,
5/12 wins) against the identical grid with zero renewal, -.0035
(.0031) against Mark. Renew takes the improved option 14.06 points
more often than Fixed (SE 9.49), but not more often than Mark.
It also takes the unprofitable option on Steady 4.03 points more
often than Fixed (SE 1.96). Discounted Thompson switches much more
quickly but guesses the delayed answer. A narrow skill did not
settle the full tradeoff.

```sh
python -m eval.scripts.effect_refresh --read results/effects/refresh.csv
python -m eval.scripts.effect_refresh --example 0
```

### Return to the failure case

[Repair check](../development/eval/scripts/effect_repair.py). Hold
the .02 prior and grid fixed. Rerun only Fixed and Renew on the
48 familiar histories from Retention. Compare with the saved controls.
Ask if the change increases the fraction of profitable choices on
Silent and reward on the equal mixture of Silent and Noisy, and
whether this suffices to reach the simple local trial rule. These
are the very cases that motivated the substitution. Use the fresh
uninterrupted lives above, not this regression check, for broader
claims.

[Repair results](../development/results/effects/repair.csv). On Silent,
Fixed chooses the improved alternative 29.86% of the time and Renew
32.34%. On Noisy both choose the incumbent about 90.7% of the time.
Renew minus Fixed earns +.0054 (paired SE .0080) on the balanced
mixture, still -.0562 (.0087) behind the simple local trial rule.
This substitution did **not** solve the original regression.

```sh
python -m eval.scripts.effect_repair --read results/effects/repair.csv
```

### Is the extra state or planning needed on the final panel?

[Removal controls](../development/eval/scripts/effect_minimum.py).
After seeing the primary comparison, use the exact same 12 lives
again. Retain the movement, cue and event computations, the grid,
the .02 prior and the same acting rule. Plain keeps just the
uncontrolled explanation in local memory. Now keeps all nine but
does not price local continuation. Next prices a single return.
Compare Renew with each in total reward, the site scores, the
two alternative fractions and answer accuracy. These are paired
diagnostics, not another 12 independent replications. Exclude the
pilot at 3660000.

### Removal result

[Paired removals](../development/results/effects/minimum.csv),
including the earlier Renew reference from refresh.csv:

| Policy | Reward / step | Spent | Plant | Steady | Silent | Answer |
|---|---:|---:|---:|---:|---:|---:|
| Plain | .5780 | .3878 | .4642 | .0894 | .6287 | .8490 |
| Now | .5776 | .4236 | .4804 | .0615 | .4090 | .8422 |
| Next | .5755 | .4133 | .4870 | .0520 | .1503 | .8466 |
| Renew | .5794 | .4280 | .4885 | .0868 | .3194 | .8432 |

Compared with Plain, richer local state and planning earn +.0402
(SE .0060) per Spent visit and +.0243 (.0070) per Plant visit.
But the improved alternative is used 30.92 percentage points less
often (SE 9.58). On Steady its use is similar. Net reward per step
is +.0014 (.0027), not a convincing gain. Against Now it is +.0018
(.0028), and against Next +.0039 (.0040). The ranking changes with
the setting. Treating every world as controllable is not the goal;
neither is treating every reward change as independent.

```sh
python -m eval.scripts.effect_minimum --read results/effects/minimum.csv
python -m eval.scripts.effect_minimum --workers 2 --save /tmp/fresh-minimum.csv
```

## Where this leaves the five cycles

[Origins](QUIET.md) showed transfer of a relevant pair of earlier
bits; [event memory](REVISION.md) carried a cue across other work;
[trial value](RETURN.md) separated the chance of changing a choice
from sheer reward variability; [lifetimes](LIFETIME.md) compared
elapsed against encounter time. Here the actual choice can change
future payoffs even if it teaches nothing new. These are related
**alternatives**, not five verified capacities of one final actor.

A next discriminating test would give the actor two equally costly
probes, one that separates its own competing explanations and one
that cannot. Compare with spending exactly as often at random. The
agent must gain enough from the distinction to pay back the cost,
including when action effects are absent. Do not prescribe probing
times, report only a forecast gain, or choose the winning control
after observing each life.
