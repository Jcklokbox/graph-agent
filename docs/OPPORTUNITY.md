# When is another attempt worth its cost?

## Start here

The actor I would keep experimenting with is **SignalAgent with learned
links and local link revision**. This is running code in the research
tree, not a change to the installed package. The cleanest result is at
the [last experiment](#reopen-an-edge-not-the-value-of-its-destination):
when two destinations swapped, choosing the better route in the second
half rose from 43.3% to 91.1% with the same model allowed to reconsider
its links. With 15% random detours, it reached only 62.7%.

```python
# From development/. Two anonymous bits and a final reward channel.
from research.signal_agent import SignalAgent

agent = SignalAgent(2, seed=7, linked=True, revise_links=True)
action = agent.step((0, 0, 0.5))
print(agent.last_decision.explain())  # pre-outcome comparison
# Supply the actual next observation to agent.learn(y) exactly once,
# then call agent.step(y). No episode boundary is needed.
```

To inspect results immediately without training anything, run
`python -m eval.scripts.link_revision --read results/opportunity/revision.csv`.
The [first comparison](#first-result-the-extra-visits-do-not-earn-a-promotion)
is a different proposal and did not justify its extra planning cost.
The [signal experiment](#a-harder-question-is-the-answer-worth-buying)
distinguishes finding out what will happen from buying a chance to act
differently. None of these establishes general intelligence. The
research actor still has two actions, exact binary frames, a short
supplied memory and a two-decision planning assumption.

## The original question

The [earlier study](DISCOVERY.md) found that a collection bonus could buy
evidence but also keep spending after it became a liability. Switching it
off from outside is not a policy. Start with a simpler case: two actions,
binary payoffs, and no effect on the next four anonymous binary sensors.
This is **not** a solution to the earlier three-decision cue task.

## What acts

[Opportunity](../development/research/opportunity.py) learns short sensor
questions and optional time cuts from the actual attempts, as before. In
the current leaf, keep two tables of wins and losses even if pooling them
costs fewer bits. For each action a, forecast p = (wins + 1/2)/(trials + 1).
For h possible visits, including the current one:

```text
V(0, N) = 0
Q(h, N, a) = p + p V(h-1, N + one win on a)
               + (1-p) V(h-1, N + one loss on a)
V(h, N) = max over a of Q(h, N, a)
```

Each possible answer gets **its own next decision**. Compare the immediate
shortfall to the *difference* in future gains. A large gain is not enough
if the other action would teach nearly as much. No invented answer enters
memory. The tree and cut stay fixed in this calculation only. Refit and
replan with the same six visits after the real outcome; there is no clock
that announces when to stop. Six is an assumption, not a learned horizon.

[An opt-in TieAgent](../development/research/tie_agent.py) uses the new
plan only for an exact tie in the real graph_agent.Agent. It leaves a
strict plan unchanged, keeps both sets of scores separate, and uses the
original step for sampling and its one prediction. Both memories then see
only the action actually taken. This keeps the installed package unchanged.
We test the actor separately because the same fallback can change the
experience on which later primary plans depend.

## Comparison fixed before the measured runs

Use paired independent exogenous tapes (pilot 902 excluded). Every choice
counts, including training and trials spent gathering evidence. No free
test, no forced exploration. 120 real choices, a fresh agent per world.
One common uniform per time determines potential rewards for all actors.
The initially better action alternates across tapes.

| World | Reward rates, first 60 -> last 60 |
|---|---|
| clear | .82/.18 throughout |
| reversal | .82/.18 -> .18/.82 |
| steady | .65/.25 throughout |
| hidden | .65/.25 -> .65/.90 |
| relation | .82/.18 or reversed by the parity of two unnamed sensors |
| noise | .50/.50 throughout |

In the hidden pair, the changed action may have been abandoned. Before its
first post-change trial, data must be identical to steady, even the action
selected on the first such trial. The runner checks this for every tape,
including the case where the actor never goes back. It also checks the
common prefix of clear and reversal.

- Local panel: 96 tapes. Original shortest-description tree with its
  pooled-or-separate choice, separate means alone (one visit), two or six
  visits, the same separate means plus [count pressure](../development/eval/scripts/collection_probe.py),
  and independent Beta draws from those same counts.
- Live bridge: 16 tapes from that set. Unmodified Agent, then exact ties
  resolved by the one- or six-visit policy. Not independent replication.
- Main comparison: six vs one, **earned reward per choice**, averaging
  worlds equally within tape. Differences against the other actors, the
  means of the true rates of chosen actions and breakdowns by world are
  diagnostics. Paired standard errors use tapes, not individual decisions.
- A payment is choosing strictly below the separate-action mean for the
  current leaf. It is not necessarily a mistake. Check first vs last 30,
  second-half reward rates, and never retrying the changed action.
  On the bridge, payments count only secondary decisions.

## First result: the extra visits do not earn a promotion

- [Local](../development/results/opportunity/local.csv): six visits
  earned 45,347/69,120, one visit 45,158/69,120. Difference +0.273
  percentage points, paired SE 0.202 points. Count pressure actually
  earned 45,574. Six visits bought no lower-mean action in the final 30
  choices of either stable direct task. In hidden it never returned to
  the changed action on **85/96** tapes, versus **28/96** with pressure.
- [Bridge](../development/results/opportunity/bridge.csv): Agent earned
  5,883/11,520. Resolving exact ties with one visit earned 7,565, with
  six visits 7,568. The latter used the fallback 11,094 times: it is
  doing most of the work, not a small correction. Six vs one adds just
  three rewards (+0.026 points, paired SE 0.435 points).

A simple learned tie resolver is promising **on this specially exposed
failure**. These results do not favor deeper planning over that control.
Detecting a change in an untried action is impossible from an identical
observed prefix. Whether re-checking pays depends on what changes and how
often; a calendar of forced reminders would assume the answer.

## Run

From `development/` with the project requirements installed:

```sh
python -m eval.scripts.opportunity_probe --example 0
python -m eval.scripts.opportunity_probe --bridge --example 0
python -m unittest discover -s tests -p 'test_opportunity*.py'
```

For all tapes replace `--example 0` by `--workers 4 --save /tmp/new.csv`.
Use a different output path per run. Use `--read` with that file instead
to inspect saved results without training.

## A harder question: is the answer worth buying?

A fresh review suggested a stronger challenge than changing a visit count.
Charge for an observation that helps the *next* decision in one place but
not in another; then silently swap those places. A useful answer must
change what the agent does, not merely predict a future reward.

[SignalAgent](../development/research/signal_agent.py) is a second acting
prototype, **not** the six-visit planner or the installed Agent. It models
each binary frame and action. Two simple forecasts compete by the
likelihood of outcomes predicted *before* they arrive: one pools past
attempts, one conditions on the previous action and reward. It sees no
task names, context roles, price, boundaries or change signal. Its
supplied memory spans one prior action and outcome; its table does not
generalize to an unseen frame. It assumes the other sensors' motion is
exogenous and estimates their next distribution by current frame.

- Draw an immediate probability from that model's posterior. This
  supplies exploration, not a calendar of checks. For each possible
  arrival, predict the next payoff of either action after a loss or win
  now. Use posterior means for those responses.
- Compare choosing the response **after** the answer (expected maximum)
  to committing **before** it (maximum expectation). The difference
  is the instrumental value of seeing that answer. Both calculations
  see the same destination. Add the immediate reward only once.
- For revision, compare the prequential likelihood of a good forecast
  which has broken down to both uninterrupted forecasts: the current
  learner and an uninformative fair coin. A candidate break at event k
  pays prior mass 1/(k(k+1)); sum over the possible past dates. If the
  ratio to the better uninterrupted forecast exceeds 20, reopen the
  reward estimates, retaining the current outcome once and retaining
  the sensory transitions. This is a fixed evidence rule, **not** a
  posterior guarantee, and the scope of revision is a design choice.

An initial pilot against only the uninterrupted learner restarted even
on early mistakes before it had learned anything. The second comparison
against the coin removes that failure in the pilot. The next comparison
uses other tapes.

### Protocol before measurement

[Signal probe](../development/eval/scripts/signal_probe.py): 96 tapes,
all 24 assignments of four anonymous frames crossed with both paid
actions and both answer polarities. Each tape has 640 pairs of choices.
On the first, keep an expected .70 reward or buy an expected .50 reward.
On the second, earn one for choosing a freshly randomized target. Only
the purchased reward in a useful context tells which action hits it.
Contexts are independently drawn each trip. All training is paid.

- **Stable**: one useful context, one dummy. **Swap**: interchange them
  after an unannounced random 256 to 384 trips.
- **Forecast**: the dummy instead predicts the following reward perfectly
  but neither second action can change it. **Price**: both cues are
  80% accurate; the free reward pays .55 in one place and .95 elsewhere.
  Only the former justifies buying.
- **Absent**: both dummy. **Appear**: one silently becomes useful. The
  runner verifies identical observed prefixes for both changing pairs.
- **Shared** reopens all reward estimates together. **Local** only
  reopens the current frame/action estimate on its own evidence.
  **Retained** never reopens. **Commit** has shared revision and can
  still use the answer on arrival, but never prices that option before
  choosing to buy. A further, analytic reference buys the same number
  uniformly across trips, with the correct decoder given for free. Its
  expected payoff uses the actual context mix, not the realized coins.

Primary: cumulative reward per trip on swap, shared vs retained and
commit, paired by tape. Diagnose wasted trials and response accuracy in
the last 80, correct buy/skip in the 80 before the candidate change and
last 80, and false restarts when nothing changed. Descriptive paired
standard errors, no claim of generalization to natural environments.

```sh
python -m eval.scripts.signal_probe --example 0
python -m eval.scripts.signal_probe --workers 3 --save /tmp/signal.csv
python -m unittest discover -s tests -p 'test_signal*.py'
```

### What it actually bought

[All paired histories](../development/results/opportunity/signal.csv).
Last 80 trips per tape. "Good" means worth buying at that price; "bad"
includes a perfectly accurate but uncontrollable forecast.

| World | Bought good | Bought bad | Earned/trip, all 640 | Same budget, blind EV |
|---|---:|---:|---:|---:|
| Stable | 96.8% | 3.1% | 1.3124 | 1.2248 |
| Swap | 86.4% | 12.7% | 1.2720 | 1.2234 |
| Forecast | 98.0% | 7.9% | 1.3065 | 1.2255 |
| Price | 95.3% | 3.4% | 1.3312 | 1.2720 |
| Absent | n/a | 4.9% | 1.1717 | 1.1742 |
| Appear | 11.2% | 5.6% | 1.1750 | 1.1898 |

On **swap**, shared revision earned 1.2720 vs 1.2081 retained
(+.0639, SE .0030; higher on 91/96 tapes), 1.2344 local (+.0376,
SE .0030), and 1.2143 commit (+.0577, SE .0043; higher on 89/96).
The late buy/skip choice was right 86.9% with shared revision vs
29.5% retained and 56.3% local. The shared learner restarted once
on 92/96 swaps, never before the swap or in the four fixed worlds.

**Interpretation.** Forgetting the failed rule locally helped stop
wasting money but did not make the other place worth another look.
Forgetting both helped here because both changed together. It could
also destroy unrelated skills. On **appear**, the old forecast does
not visibly fail: a newly informative offer was bought only 423/3,770
times late. The learner did worse than the blind budget reference.
Neither a universal exploration strategy nor autonomous discovery of
the right scope of revision follows from the positive result.

### Does the second mechanism work inside a real decision loop?

Pre-measurement check: [SignalTieAgent](../development/research/tie_agent.py)
supplies **only** the exact ties of Agent on the two-bit swap problem.
Compare the original, retained, commit and shared resolvers on eight fresh,
balanced-action and polarity tapes. The full primary plans can cease to
tie, and those strict choices must still update both memories. Draws for
the resolver use a fresh seed per real transition for query purity; they
are not the same random stream as standalone SignalAgent. Count every
trial and every primary tie. Small integration check, not a holdout for
the whole project.

```sh
python -m eval.scripts.signal_bridge --workers 3 --save /tmp/bridge.csv
```

[Eight-tape transfer](../development/results/opportunity/signal-bridge.csv):
Agent earned 5,696 across 5,120 trips; the shared resolver earned 6,144.
Its primary tied on 8,459/10,240 actions. It made the right late
buy/skip choice 72.3% of the time vs 48.0% for the original. Yet **1.200
per trip is exactly the expected value of never buying** (keep .70 and
guess for .50). A post-hoc check using the actual free-reward coins
plus a fair guess gives 6,142. Improvement over a weak baseline is not
evidence of a useful controller as a whole. Separate random streams
and different tapes also prevent attributing the difference from the
standalone result solely to strict primary choices.

### What else did the failure invalidate?

Next test, on 96 fresh tapes: start with *two* useful answers. Then flip
the needed response to the same signal in one or both places. Compare
again to the role swap, where one opportunity silently becomes valuable.
The roles are hidden; both useful cues pay the same as before.

- **Frame**: build change evidence across actions at each observed frame.
  Reopen both actions there. **Path**: at the same alarm, also reopen
  decisions at any frame whose observed exits have led *only there*.
  One predecessor edge, no supplied pairing. The point of paying can be
  one action earlier than the failed expectation.
- **Reopen**: at a shared alarm compare old and clean models per
  frame/action, by their predictive likelihood from then on. Keep at most
  one older model per key. A second alarm retains only the stronger one.
- Compare to shared and retained. Count all 640 trips; inspect reward in
  each place for the first 80 after the change. The primary trade-off is
  whether path protects the unchanged place versus shared on one flip,
  and whether this protection costs anything on swap.

```sh
python -m eval.scripts.signal_scope --workers 3 --save /tmp/scope.csv
```

[Scope results](../development/results/opportunity/signal-scope.csv):
after only one mapping flipped, the unchanged place earned 1.481 in
the first 80 post-change trips with path, versus 1.292 under shared
revision. Lifetime differences (path minus shared, reward/trip, paired SE):

| One flip | Both flip | Swap good and dummy |
|---:|---:|---:|
| +.0263 ± .0028 | -.0114 ± .0029 | -.0396 ± .0032 |

On one flip, path also beat reopening only the failed frame (+.0148)
and mixing old and clean forecasts (+.0117). On swap, it bought or
skipped correctly only 52.3% late, versus 87.5% for shared. An observed
edge is a helpful boundary for some failures but does not tell which
other conditions changed with it. The actor does not yet infer that
scope on its own.

### Is a strict primary score enough to overrule an answer?

A post-hoc check reran just the response learner using the same fresh
draw seed per transition as the eight-tape bridge, not its original
standalone RNG. It earned 6,372 instead of 6,144 on the same tapes.
On the three tapes with *only* primary ties the returns matched exactly;
on every other tape they went down under tie-only arbitration. This
motivates a different, opt-in actor, not a change to the default.

[MotionAgent](../development/research/tie_agent.py) compares two predictions
of the next sensor frame from the current one: pooled or conditioned on
the actual action. Both spread one prior count uniformly over the possible
binary frames. At over 20:1 cumulative predictive evidence for dependence,
use the whole primary plan; otherwise use the answer-aware plan even if
the primary had a strict preference. **Both always learn the one chosen
transition.** Evidence of action-dependent motion is not proof of control,
particularly with hidden causes. One score currently covers the whole
environment and can be slow to change.

[Check](../development/eval/scripts/motion_probe.py): reuse the eight
exposed swap tapes for exact stream matching, then test a contrary case.
One action takes the learner to a frame that pays 1 on the following
decision. The other pays an immediate .25 in expectation but reaches
a frame paying 0. No scripted actions, all 96 trips count. Compare graph
alone, tie resolver, matched response model and motion arbitration on
all 24 placements of the origin and destinations. Check both plans'
acting scores for finiteness. Contrast to 1 from consistently taking the
good route and .625 expected from choosing a route uniformly.

```sh
python -m eval.scripts.motion_probe --workers 3 --save /tmp/motion.csv
```

[Motion](../development/results/opportunity/motion.csv): on the eight
swap tapes there was no switch to the graph controller; the matched
stream reproduced all actions and earned 6,372. On controlled routes the
graph alone earned .7956/trip, ties .7582, motion .7079 and matched .5968.
Motion used the graph for 4,063/4,608 decisions but still lost to it.
Reversing even early preferences changes which evidence is seen later.
The installed model emitted a divide-by-zero warning in the log of the
idle probability on some two-bit trajectories. Both plan scores were
checked for finiteness at each motion-probe decision; none failed.

### What if both demands occur in one life?

[Mixed test](../development/eval/scripts/mixed_probe.py), planned after
a 64-trip latency pilot on an excluded tape. Interleave the controlled
route (probability 1/2), a paid useful answer (1/4) and its dummy (1/4)
in an uninterrupted stream of seven anonymous three-bit frames. No
context switch signal or resets from the experimenter. Short lifetime:
256 trips on each of eight fresh tapes, crossing response polarity,
paying action and good route. Compare graph alone, matched response
learner alone, motion using all evidence, and **local** motion using
only evidence of action-dependent arrivals at the current origin.
The latter can send different choices to different plans without
knowing which problem generated them. Count every reward, not just
whether the choice of plan looks sensible.

```sh
python -m eval.scripts.mixed_probe --workers 2 --save /tmp/mixed.csv
```

[Mixed](../development/results/opportunity/mixed.csv): 1.0420/trip
local vs .9819 global, .9688 graph and .9126 matched. The local rule
used the graph for 947/1,000 route starts and 0/1,048 signal starts;
it earned .8370 on routes and 1.2376 on signals. The gate can recognize
the distinction in this task, but losing a sixth of the reward on
deterministic routes is not satisfactory.

### One model instead of a vote

The most economical change is in SignalAgent itself. With
`linked=True`, reuse the evidence by origin without a threshold.
Weight the observed distribution of destinations under the chosen
action by the posterior probability of action-dependent motion (equal
prior odds), and the pooled empirical distribution by the remaining
weight. With no observations of that action yet, use only the pooled
distribution. These are smoothed *model weights* on empirical links,
not invented destination observations. Value the next response at
each destination as before. No primary planner or separate voting
system is involved.

A prototype with the bridge's random stream looked strong on the
already exposed routes. [Fresh check](../development/eval/scripts/linked_probe.py):
48 tapes per task, public SignalAgent RNG and identical settings except
`linked=False` vs `True`. Cross both good actions with all 24 route
layouts. Also reverse the two destinations silently after 48 trips
(**turn**), without changing which action can pay the immediate bonus.
Use fresh mixed, swap and silent-appearance tapes. Count *all* trips.
The turn challenges a deliberate limitation: the revision rule is for
reward laws, not sensor links.

```sh
python -m eval.scripts.linked_probe --workers 2 --save /tmp/linked.csv
```

[Fresh result](../development/results/opportunity/linked.csv), earned
per trip, paired SE on the difference. "Plain" here means SignalAgent
without linked motion, **not** the installed Agent.

| Task | Linked | Plain | Difference |
|---|---:|---:|---:|
| Stable route | .9408 | .5601 | +.3806 ± .0253 |
| Turn | .8014 | .8698 | -.0684 ± .0203 |
| Mixed | 1.0960 | .9099 | +.1861 ± .0137 |
| Swap | 1.2663 | 1.2636 | +.0027 ± .0053 |
| Appear | 1.1687 | 1.1669 | +.0018 ± .0031 |

Every route and mixed tape improved. In mixed, the benefit was entirely
on routes (.9496 vs .5762); signals earned 1.2416 for both. In turn,
the previously tempting action gets both the immediate bonus and the
good destination after the change. A learner attracted to that bonus
from the start is accidentally well placed. The loss is real, but not a
clean estimate of relearning speed. Also, the model uses the same
immediate reward probability at every predicted destination. Arbitrary
dependence between reward and arrival would invalidate that assumption.

### Reopen an edge, not the value of its destination

With `linked=True, revise_links=True` apply the change test separately
to outgoing transitions at each observed origin. Predict the next frame
with the same local model odds but smoothed probabilities. The reference
puts equal mass on previously observed exits, plus one prior count
spread over all binary frames. All probabilities use **only earlier
attempts**. If the evidence test fires, reset this origin's shared and
action-conditioned edge counts, then record the actual observed edge
once. Neither learned payoffs nor links elsewhere are cleared by that
test. Reward revision can still fire separately.

An exploratory uniform-over-all-frames reference almost never noticed
a noisy reversal in the pilot. The next comparison uses the reference
above on 48 new tapes. [Route revision](../development/eval/scripts/link_revision.py):
cross both initial actions with all 24 frame placements. Zero immediate
reward on either action, 48 choices of route before and after the
possible change. The change is never announced. Compare stable and
reversing routes, both deterministic and with a 15% independent chance
of arriving at the other destination. Keep the bonus condition only as
a diagnostic. The unrevised and revised link models are otherwise the
same. Check the full common prefix before the first differing arrival.

```sh
python -m eval.scripts.link_revision --workers 2 --save /tmp/revision.csv
```

[Results](../development/results/opportunity/revision.csv). Correct
route choices after the possible reversal, not rewards (they differ
under random detours). Each cell covers 48 tapes x 48 choices.

| Condition | Fixed links | Revisable | Tapes with a link alarm after halfway |
|---|---:|---:|---:|
| Stable | 98.5% | 98.5% | 0/48 |
| Reversed | 43.3% | 91.1% | 48/48 |
| Stable, 15% detours | 98.0% | 98.0% | 0/48 |
| Reversed, 15% detours | 37.5% | 62.7% | 32/48 |

No link alarm before halfway in these runs. With a deterministic reversal,
both actors made 2,099/2,304 correct choices before it. Afterwards:
997 vs 2,098. Over *all* trips the revised actor gained .2389 reward per
trip (paired SE .0120), higher on all tapes. With detours: +.0803
(SE .0119), higher on 32 tapes and tied on 16. The original bonus case
also improved (+.1927, SE .0167), but mixes two incentives.

**One actual trajectory, zero-based tape 0, clean reversal.** The actor
took the old route on trips 49 to 52, counting trips from one. On the
fourth unexpected arrival its forecast for the observed place was .068;
the reference assigned .495. Accumulated log evidence 4.66 exceeded
log(20). The agent reopened the exits of that origin, not the utilities
of the destinations. It did **not** infer that the other action must
now be good. At trip 53, a posterior draw favored trying it. The
destination paid as remembered; all final 44 choices were correct.
There was no reward-law reset. The change record can be inspected in
`agent.motion.revisions` and the real pre-outcome comparison in
`agent.last_decision.explain()`.

**How much experience does that require?** Post-hoc sensitivity using
the same seeds and changing only the number of trials in each half.
These are not independent replications. With 12 prior trips, the
learner triggered no link alarms even on the clean reversal, and only
35.6% of the next 12 choices were correct. With 24, 48 or 96 prior
trips it triggered on all 48 clean reversals. On noisy reversals the
corresponding counts over all four lengths were 0, 4, 32 and 46 out
of 48; second-half choices were 37.5%, 41.9%, 62.7%, 84.1% correct.
No second-half alarm occurred in the fixed noisy control. Varying both
halves also varies the time available to recover, so this is not a
minimum training-length estimate.

```python
from eval.scripts import link_revision as probe
for n in (12, 24, 48, 96):
    probe.HALF = n  # environment only; no parameter enters the learner
    for w in ("turn", "noisy-turn", "noise"):
        rows = [probe.episode(i, "revise", w)[0] for i in range(probe.N)]
        print(n, w, sum(r.later_alarms > 0 for r in rows),
              round(sum(r.after for r in rows) / (n * len(rows)), 4))
```

**Follow-up: hold recovery fixed.** Replay the same deterministic
reversal with exactly 48 trips after it. Correct choices out of 2,304:

| Prior trips | Fixed links | Revisable | Tapes with an alarm |
|---:|---:|---:|---:|
| 12 | 1,837 | 1,837 | 0/48 |
| 24 | 1,553 | 2,104 | 48/48 |
| 48 | 997 | 2,098 | 48/48 |

No alarm does not mean no learning. A short prior history is easier to
overcome simply by adding recent observations. Longer histories made
the unchanged map harder to dislodge, but also made its failure easier
to establish. These are selected history lengths, not a threshold.

<details>
<summary>Reproduce the fixed recovery window from development/</summary>

```python
from eval.scripts.signal_probe import FRAMES
from research.signal_agent import SignalAgent
from random import Random
def test(i, prior, revise):
    home, good, poor, _ = FRAMES[i%24]
    a = SignalAgent(2,Random(485000+i).getrandbits(64),linked=True,revise_links=revise)
    x = (*home,.5)
    right = []
    for t in range(prior + 48):
        correct = i//24 ^ int(t>=prior)
        hit = int(a.step(x)==correct)
        y = (*(good if hit else poor),0)
        a.learn(y)
        a.step(y)
        x = (*home,hit)
        a.learn(x)
        if t>=prior:
            right.append(hit)
    return sum(right[:12]),sum(right),bool(a.motion.revisions)
for age in (12,24,48):
    for revision in (False,True):
        rows = [test(i,age,revision) for i in range(48)]
        print(age, revision, tuple(map(sum, zip(*rows))))
```

</details>

**Decision.** Keep the linked actor and the optional revision rule as
a research candidate. Do not promote the tie breaker or evidence gate
as a package default. A next test should include a world where the
immediate reward and next place are correlated given the action.
No result here solves the unobserved improvement of an abandoned option.
