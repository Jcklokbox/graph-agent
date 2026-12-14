# Which earlier experience should change the next choice?

## Start here

The actor worth carrying forward is [OriginAgent](../development/research/origin_agent.py)
with `pairs=True`. This is a working **research** controller, not the
installed `graph_agent.Agent`. It can compare ignoring the previous
scene, retaining one anonymous bit, or retaining a pair. It learns how
much to trust each distinction from the real outcomes predicted before
they arrive. No task-specific rule or sensor index is given to it.

```python
# From development/. The final coordinate reports the preceding reward.
from research.origin_agent import OriginAgent

agent = OriginAgent(4, seed=7, pairs=True)
action = agent.step((0, 0, 1, 1, 0.5))
# Take the action. For an example actual observation y:
y = (0, 1, 0, 0, 1)
agent.learn(y)
next_action = agent.step(y)
print(agent.last_decision.explain())  # captured before seeing its outcome
```

- [One continuous life](#one-life-result): 1.151 reward per encounter vs
  .992 for the previous linked research actor and 1.122 for memorizing
  entire departure frames. A direct reward reversal remained difficult.
- [Transfer and ambiguity](#interaction-results): complementary responses
  at unseen departures could be inferred when the evidence separated
  competing sensor pairs. Two indistinguishable histories still gave
  chance-level transfer until new feedback arrived.
- [Simplification](#counter-results): four counts per branch also solved
  transfer. The richer response model made its case elsewhere, in
  recovery from a silent change and in the mixed lifetime.
- [Cost](#retention-results): more useful abandoned offers were recovered,
  but checking still hurt when nothing changed.

For an actual learned example, run
`python -m eval.scripts.quiet_interactions --example 0`. In the decision
trace, each weight describes a predictive **question**, not the chance
that a particular sensor causes reward. For cached results without
training, run `python -m eval.scripts.quiet_life --read results/quiet/life.csv`.

The rest of this log follows the research in order. **Previous** means
SignalAgent with its link model and local link revision, not the
installed controller. The first cost experiments use ResponseAgent;
the later departure and mixed experiments use the same underlying
planner with the additional one-frame memory. All are restricted to
two actions, exact binary sensors and binary payoffs. The horizon,
available questions and response-change rate are supplied. There are
no general-intelligence claims or changes to the production path.

## Question

A previously useless and costly act can start to reveal an answer. Until
the agent tries it again, this can be indistinguishable from no change.
There is no way to guarantee discovery without sometimes paying for
nothing. Is a small model of uncertain response rules worth that cost?

## The candidate and its assumptions

[ResponseAgent](../development/research/response_agent.py) replaces the
reward memory of the linked two-decision actor from the [previous
study](OPPORTUNITY.md). It retains its learned sensor links and their
local revision. No change to the installed package. The actor sees only
binary sensor frames and the reward of the action it actually took.

At each place, separate the paths by the preceding action. One expert
predicts an empirical win rate for each current action, with a half-win
and half-loss prior. Others consider **every** binary function of the
last reward and the current action. Each can be exact or noisy (75%
reliable). Give the empirical predictor half the initial weight and
divide the rest equally over these 32 maps. These are assumptions,
not discovered sensor representations or discovered noise levels.

Each local visit has an assumed chance h = .005 of drawing the active
predictor anew from that prior. If a path has gone untested for d
visits to this same place, the prior weight is 1 - (1-h)^d. Other
places do not age it. This is uncertainty, not a calendar of mandatory
checks. For a real outcome multiply the resulting weights by each
predictor's pre-outcome likelihood, normalize and update the plain
counts once. Renewal never erases those counts or reports a fake reward.

For the current choice use the mixture means. At each predicted next
place, sample one whole response function per candidate action, shared
by both possible answers. Price the next best response after observing
the answer. Only score this hypothetical function; do not memorize
it. On arrival replan from experience, not from the draw. This is
optimistic about exploiting a hypothetical function on the spot.
The frozen decision also shows the scores without that draw.

## Comparison before measurement

The [paired probe](../development/eval/scripts/quiet_probe.py) uses 48
new tapes, different from mechanism pilots. The pilots compared pooled
vs path-specific ordinary rates, sampling now or later, noisy vs exact
maps and a few assumed renewal rates. They were used for design, not
held out. The final h is fixed, **not learned**.

Use the earlier two-place, 640-trip paid-answer task. Each trip offers
an immediate reward with probability .70, or .50 if buying. The next
choice earns one for matching a fresh hidden bit. Initially neither
place gives a useful answer. At a uniformly drawn trip 256..384, one
may silently become useful: when buying there, the first reward now
identifies the bit, with an unknown fixed polarity. The negative control
remains unchanged. The change date and even the fact that there are two
decisions in a trip are not inputs. Check that actions match through
the first *actually different* revealed observation, not just the date.

- **Previous:** SignalAgent with learned and revisable links.
- **Fixed:** same new model but h = 0. **Seen:** h per encounter on
  that path only, without aging from other arrivals at this place.
- **Mean:** use posterior averages throughout. **Revisit:** the full
  new actor.
- **Cells** and **fast:** same planner and four input combinations but
  separate discounted beta counts, sampled for the next responses.
  Counts retain .995 or .95 per local visit. No fixed map family.
- Never buying yields 1.20/trip in expectation. Also compare to buying
  the same total number at uniformly random times with *perfect* use
  of any useful answer. This is an analytical expectation, not a policy
  told when the change occurs.

Primary: lifetime reward/trip for revisit vs previous and the simple
cells controls. Report each world and their equal average within tape.
Use paired standard errors across tapes, not decisions. Also report
late purchase fraction in the potentially changing place (last 80),
second-step accuracy conditional on buying there after the potential
change, and failure ever to return. Choice frequency alone is not a win.

### Results: a return is not the same as a gain

[48 paired tapes](../development/results/quiet/quiet.csv). Never back and
late purchases refer to the potentially changing place after the hidden
change. Return includes every reward, even during initial learning.

| Policy | No change | Improvement | Late purchases if useful | Never back |
|---|---:|---:|---:|---:|
| Previous | 1.1696 | 1.1817 | 19.7% | 1/48 |
| Fixed | 1.1696 | 1.1808 | 15.6% | 16/48 |
| Seen | 1.1622 | 1.1869 | 51.7% | 4/48 |
| Mean | 1.1749 | 1.1916 | 27.1% | 29/48 |
| Cells | 1.1525 | 1.1882 | 66.4% | 0/48 |
| Fast | 1.1201 | 1.1885 | 75.2% | 0/48 |
| Revisit | 1.1534 | 1.2072 | 87.9% | 0/48 |

Revisit minus previous: +.0255 per trip (paired SE .0057) with
improvement, **-.0162** (.0045) without. Equally weighted: +.0047
(.0044). Balanced differences vs cells and fast: +.0099 (.0042)
and +.0260 (.0046). Against mean alone: -.0029 (.0057).

The previous agent tried the option again at least once on 47/48
tapes. Just getting it to check *once* is not a solution. In the
last 80 trips the new agent bought 1,658/1,886 useful opportunities
(previous: 372). It used the purchased answer correctly on 4,945
of 5,063 attempts after onset. At the same total purchase count,
uniform allocation with perfect use had expected return 1.1753.
The new policy beat this reference by .0319 (SE .0042), but the
difference from never buying at all was only +.0072 (SE .0043).

The negative control matters: the new policy spent 6,314 purchases
on nothing, versus 4,706 previously. That is an extra 1,608 purchases
at .20 expected cost each. Its mean return across both worlds
was 1.1803, below the 1.20 no-purchase reference. There is no case
here for replacing the old policy unconditionally.

From `development/`:

```sh
python -m eval.scripts.quiet_probe --read results/quiet/quiet.csv
python -m eval.scripts.quiet_probe --example 0
python -m eval.scripts.quiet_probe --workers 3 --save /tmp/fresh-quiet.csv
python -m unittest discover -s tests -p 'test_response*.py'
python -m unittest discover -s tests -p 'test_quiet*.py'
```

## Can a possible answer pay for itself?

The first version sampled *all* of a hypothetical response function.
A favorable guess could make a route look better even if no possible
answer changed the next choice. Consider two independent changes.

1. **Anchor** each fixed response at its learned payoff. If the
   current win probability is p, a future action has an average payoff
   m before that answer, and a sampled win-minus-loss contrast d,
   use m - p d after a loss and m + (1-p) d after a win. Clip **d**
   to the feasible interval so both rates remain valid. Either fixed
   response still earns m in expectation. Now only the opportunity to
   react to the answer can change a future score. This is a planning
   restriction, not a posterior draw or a claim that the mean is right.
2. **Share** ordinary rates only where the data support this. At each
   place and action, reuse [Law](../development/research/signal_agent.py)
   to compare pooling ordinary rates and splitting by the preceding
   action. Weight by predictive likelihood. Response maps stay on their
   own path. Sharing cannot fabricate an observation on an unused path.

An eight-tape pilot suggested fewer purchases if we held fixed payoffs
constant. It also tried pooling the current rates only. That would make
current and planned predictions inconsistent; the actual sharing
variant uses the same law at both decisions.

[Cost comparison](../development/eval/scripts/quiet_cost.py): 48 new
paired histories, all four combinations, previous actor, and a simple
myopic control drawing immediate payoff rates per place with no history
or planning. Compare **both** to revisit alone, previous and myopic on
actual lifetime return, including the cost in the unchanged twin.

A secondary check replaces the immediate coins with their expectations
and the uninformed second choices with .50. Per trip, start at 1.20,
subtract .20 per purchase, add the realized second reward minus .50
only on purchased informative trips. This removes some luck without
assuming the agent decodes the answer correctly. It is not a new
reward supplied to the actor.

### Cost result

[Fresh pairs](../development/results/quiet/cost.csv). Each return is
earned reward per trip. The negative control column counts all its
purchases per tape. The last column is conditional on the useful place
in the final 80 trips of the improvement world.

| Actor | No change | Wasted purchases | Improvement | Late useful purchases |
|---|---:|---:|---:|---:|
| Previous | 1.1752 | 82.9 | 1.1784 | 8.5% |
| Myopic | 1.1867 | 59.3 | 1.1869 | 2.3% |
| Revisit | 1.1619 | 134.2 | 1.2165 | 90.3% |
| Anchor | 1.1682 | 101.6 | 1.1927 | 44.0% |
| Share | 1.1685 | 102.5 | 1.2083 | 86.1% |
| Both | 1.1768 | 78.6 | 1.2032 | 52.5% |

Both minus revisit: +.0148 (paired SE .0063) for no change and
-.0133 (.0059) for improvement. The saving comes at a cost. On 14/48
improvements it never tried the useful option again. Balanced across
both worlds it gained .0132 (.0047) over the previous actor but only
.0032 (.0054) over the immediate-payoff learner. **Do not conclude
that active testing pays off in general.** Sharing alone retained much
more of the recovery. It is the more interesting candidate for transfer.

On tape 0, trip 426 (zero-based), the anchored and shared agent would
have kept the higher immediate payoff: scores .938 vs 1.145. Instead
it sampled a response with .282 potential gain from the answer, raising
the first score to 1.220. There had been 11 observations on this path,
with a current gap of 110 local visits. The actual answer was 0. Upon
arrival the agent replanned, took action 1 and got no reward. **The
imagined response was not a learned skill.** The actor stopped buying
at the useful place by the final window.

```sh
python -m eval.scripts.quiet_cost --example 0
python -m eval.scripts.quiet_cost --read results/quiet/cost.csv
python -m eval.scripts.quiet_cost --workers 3 --save /tmp/fresh-cost.csv
```

## Did the agent collect better examples or use them better?

Replay the first paired panel through three memories. For every run
verify the original summary and compare the collector's final readout
to its own replay. All three readers see the exact same chosen
transitions, no unchosen outcomes. They do not act during replay.

Compare their predicted rewards for both possible signals and choices
at the potentially useful place. After 80 post-onset trips and at the
end measure the mean squared error against the four true probabilities,
accuracy if the better predicted action were taken on each equally
likely bit (ties split), and value of observing the signal with a
known fair bit. This readout uses task knowledge in the evaluator
**only**. It is not the policy's realized payoff. In the unchanged twin
all true probabilities are .5. Also count collectors that had tried the
act but skipped it on the last eight local opportunities before onset.
The checkpoint and subset are diagnostic, not new independent tapes.

### Readout on the same histories

[Frozen forecasts](../development/results/quiet/knowledge.csv). Each
entry is average accuracy when both possible answers are presented to
the predictor with equal weight. No exploration, no further learning,
no reward earned.

| Collector | Reader | 80 trips after change | End | End probability MSE |
|---|---|---:|---:|---:|
| Previous | Previous | 63.5% | 68.8% | .1982 |
| Previous | Revisit | 67.7% | 94.8% | .1182 |
| Previous | Cells | 67.7% | 91.7% | .1462 |
| Revisit | Previous | 72.9% | 99.0% | .0985 |
| Revisit | Revisit | 87.5% | 99.0% | .0503 |
| Revisit | Cells | 79.7% | 98.4% | .0917 |

Both contributions matter. With the previous collector's 26.9 purchases
in the changed place after onset, a different memory read the same data
better. With revisit collecting 105.5, even the previous reader usually
knew what to do. The simpler discounted counts were competitive. In the
unchanged twin the previous reader was **closer to the true probabilities**: MSE .0049
vs .0119 on the former collector's experience, .0095 vs .0169 on
revisit's. This is not a general gain in predictive accuracy.

Among previously dormant histories, 30/31 previous and 15/15 revisit
collectors tried again, but only 10/31 and 14/15 respectively ended
with both responses correct under their own forecasts. These are
different, behavior-selected subsets, not a paired comparison.

```sh
python -m eval.scripts.quiet_knowledge --read results/quiet/knowledge.csv
python -m eval.scripts.quiet_knowledge --workers 2 --save /tmp/fresh-knowledge.csv
```

## Same arrival, different past

What if two different departures lead to one identical place, and the
same answer can now mean **opposite** things? A memory indexed by the
arrival, the preceding action and its payoff cannot in general represent
this. The agent could still learn to buy in only one kind of place,
effectively using its own action as a limited memory.

[OriginAgent](../development/research/origin_agent.py) changes the
prediction inside ResponseAgent, not the action rule. In each existing
response memory, compare ignoring the previous sensor frame (prior
one half) against asking each of its individual bits (the rest of the
prior, equally divided). Each candidate assigns probability to the same
realized payoff **before** its own update. Weight by the product of those
probabilities. The chosen hypothetical response also draws which
distinction to use. For the present decision the source is where the
previous action was taken; when considering the next arrival it is here.
The implementation supplies a one-frame memory and this explicit class
of questions. It cannot invent arbitrary features.

[Transfer protocol](../development/eval/scripts/quiet_transfer.py), after
a two-tape latency pilot with excluded seeds:

- 24 fresh histories, one for each permutation of four anonymous sensors,
  with polarity masks and the purchase action varied. 384 trips from
  six ordinary departure frames, then 64 trips from **two new
  combinations** of the same bit values. Only the evaluator knows this
  boundary. All choices count.
- A phase bit distinguishes departure and arrival; all arrivals are
  identical. One independently drawn departure bit c can change how
  the paid answer should be interpreted. Two other bits d,e have
  probabilities 1/4, 1/4, 1/2 for 00, 01, 10. Only 11 occurs in the
  last 64 trips. In particular c and d are independent fair bits in
  training. The price and payoffs are as above.
- **Cue:** the correct reply is the purchased bit XOR c XOR an unknown
  fixed polarity. **Flat:** no c. **Pair:** use c XOR d instead of c,
  an intentional limit for single questions. **Dummy:** even the
  purchased bit is independent of the target.
- Compare pooling, remembering the exact preceding frame, and the
  weighted single-bit alternatives. Before even the first new frame can
  arrive through the preceding learn call, after 383 trips, read the
  frozen prediction for both new departures, both possible paid
  answers and both actions. This tests transfer conditional on buying,
  **not** whether the actor would choose to buy. Separately count
  actual earnings while decisions and learning continue over all
  64 novel trips. The primary comparison is novel reward/trip on cue,
  against both controls. Include training return and all counterexamples.

### Transfer result

[All histories](../development/results/quiet/transfer.csv). Unseen
accuracy is the frozen two-answer readout. Novel reward counts **all**
64 subsequent trips as learning continues, including trials that did
not buy. These are different measurements.

| World | Frozen: pooled / exact / bit | Novel reward: pooled / exact / bit |
|---|---:|---:|
| Flat | 100 / 50 / 100% | 1.478 / 1.338 / 1.478 |
| Cue | 50 / 50 / 100% | 1.153 / 1.352 / 1.471 |
| Pair | 50 / 50 / 50% | 1.124 / 1.345 / 1.298 |
| Dummy | 50 / 50 / 50% | 1.143 / 1.149 / 1.123 |

On cue, exact frame memory scored 99.0% on the known support but
could not differentiate the two actions on new frames. Single questions
assigned over half the predictive weight to the relevant bit on all 24
tapes (mean .977) and ranked all 96 held cases correctly (24 tapes x
two new departures x two answers). These are **not 96 independent
runs**. In live use it bought 1,308/1,536 times and responded correctly
on 1,303 purchases. Novel return gain: +.3177 per trip vs pooling
(paired SE .0244), +.1191 vs exact (.0130). Training return was
1.4554 vs 1.1530 and 1.4095 respectively.

Example, tape 0: at two departures never yet encountered, (0,0,1,0)
and (0,1,1,0), the purchased bit 0 led to predicted payoffs (.995,.243)
and (.604,.991) for the next actions. The preferred action reversed
even though the arrival was identical. The ranking is useful without
precise probabilities: .604 is much too high for the wrong choice.

This fails on pair. Exact memory still achieved 99.7% on the training
support but the single-question model only 52.1%. It trails exact by
.0475 per novel trip (paired SE .0237). Neither a successful transfer
on cue nor the failure on pair is evidence about arbitrary memory spans.

```sh
python -m eval.scripts.quiet_transfer --example 0
python -m eval.scripts.quiet_transfer --read results/quiet/transfer.csv
python -m eval.scripts.quiet_transfer --workers 3 --save /tmp/fresh-transfer.csv
```

## A second question, and a case that cannot be answered

The pair failure motivated an explicit extension; it is **not** a
blind discovery of the need for conjunctions. With `pairs=True`,
include every unordered pair of previous bits. Allocate half the
initial weight to ignoring the source, a quarter to individual bits
together, and a quarter to all pairs together, regardless of how many
there are. Each pair can have four groups; no particular Boolean rule
is selected in advance. This adds quadratic work in the sensor count.
There is still no learned search over arbitrary history.

[Follow-up](../development/eval/scripts/quiet_interactions.py), 24 new
tapes following one excluded timing pilot. Same training and transfer
sizes. Compare exact, single and pair-enabled memory. The original
one-bit task and XOR interaction test whether the extended memory
keeps one ability while addressing the known failure. **Gate** changes
the relation: only one of four input combinations reverses the answer
(mapping masked independently on each tape). Primary evidence is
actual novel return/trip on pair versus exact and single memory; report
frozen decoding on all three worlds.

**Left/right twins:** two sources of evidence agree for all 384 training
trips and disagree on the last 64. One world follows the first and one
the second. The two interpretations are observationally identical on
the training support. The runner verifies the common history through
the first distinguishing purchase. The frozen reaction cannot be
correct on both alternative readings of a new source. Compare it to
the same readout after the 64 real opportunities to learn. This is a
limit on identification, not an instruction to keep sampling.

### Interaction results

[Fresh transfers](../development/results/quiet/interactions.csv).
Frozen accuracy before any held-out experience, then **actual** reward
per novel trip. Each entry is exact frame / single questions / including
pairs. The transfer worlds share random tapes and are not independent
replications of one another.

| Task | Frozen accuracy | Novel return |
|---|---:|---:|
| One relevant bit | 50.0 / 100 / 100% | 1.345 / 1.464 / 1.467 |
| Two bits, XOR | 50.0 / 49.0 / 100% | 1.311 / 1.264 / 1.453 |
| Two bits, one exceptional input | 50.0 / 63.5 / 100% | 1.348 / 1.357 / 1.483 |
| Ambiguous, first explanation | 50.0 / 50.0 / 50.0% | 1.283 / 1.464 / 1.457 |
| Ambiguous, second explanation | 50.0 / 50.0 / 50.0% | 1.258 / 1.435 / 1.412 |

On XOR, the pair-enabled model gained .1419 per novel trip (paired SE
.0148) over exact memory and .1895 (.0234) over the single questions.
The true pair had mean predictive weight .911 and over half on 22/24
tapes. Ranking well is not certainty about the best explanation. On
the exceptional-input task the gains were .1354 (.0112) and .1257
(.0259). On the single-bit task it retained essentially the same
return as the single questions (+.0039, .0089).

The left/right twins contain a useful warning. At the end of training
the extra questions ranked choices no better than a coin toss on new
inputs, and squared error .2771 was **worse** than saying .5 throughout
(.25). After 64 more trips the frozen readout was correct on all tested
inputs in both twins. The single-question model also got there and
earned more while learning in the second twin: pairs minus single
-.0228 per trip (.0085). These results support transfer of certain
departure distinctions, not arbitrary composition or calibrated
confidence.

```sh
python -m eval.scripts.quiet_interactions --example 0
python -m eval.scripts.quiet_interactions --read results/quiet/interactions.csv
python -m eval.scripts.quiet_interactions --workers 3 --save /tmp/fresh-interactions.csv
```

## Retention check on one configuration

A new predictor that gives up the earlier abilities would be a poor
successor. [Rerun](../development/eval/scripts/quiet_retention.py) the
**same** `OriginAgent(2, seed, pairs=True)` with no task-specific flags
on the first 48 paid-answer tapes and the 48 prior link-revision tapes
with no immediate bonus. Compare to the saved SignalAgent with revisable
links. This uses fresh agents per history but **reuses** the exposed
tapes; it is a compatibility check, not independent evidence about new
environments or concurrent skills. Route scores count actual reward
and correct choices after halfway separately.

### Retention results

[Saved comparison](../development/results/quiet/retention.csv). With
the very same pair-enabled model, late useful purchases in the silent
improvement case rose to 93.1% (previous: 19.7%). Return/trip gained
.0236 (paired SE .0045). In the unchanged twin it bought 16.9% of
late offers at that place instead of 6.4%, losing .0176 (.0044).
This **did not remove the cost of checking**.

After a clean route reversal, 91.4% of choices were correct (previous:
91.1%); both detected a broken link on all 48 tapes. Under 15% detours
both reached 62.7% correct, with 28/48 and 32/48 link alarms respectively.
No later alarm occurred in the fixed controls. Detecting a link failure
is not the same as making the right decision.

```sh
python -m eval.scripts.quiet_retention --read results/quiet/retention.csv
python -m eval.scripts.quiet_retention --workers 2 --save /tmp/fresh-retention.csv
```

## One stream, not just one configuration

A final [combined test](../development/eval/scripts/quiet_life.py) uses
24 new tapes, one learner per policy and tape, and **no reset** over
720 encounters. An excluded pilot checked cost and control flow. Every
encounter type has a different observable frame or set of frames, with
four anonymous coordinates. Type names and boundaries are never given
to the agent. The controls are the previous linked, revisable
SignalAgent and the new actor with exact or single-question memory.

- 40% chance of the two-feature paid-answer problem, with unseen
  departure combinations from encounter 560 onward (zero-based).
- 20% each of a route whose exits reverse at 300, a separate useless
  offer that silently becomes informative at 240, and a **single-step**
  immediate action paying .8 vs .2 whose preference reverses at 480.
- Generate the entire encounter sequence independently of policy.
  One outcome per actual action, including on direct steps. Compare
  lifetime reward per encounter, paired by tape. Report per-task
  changes as diagnostics, not separate independent experiments.
  No learner knows the switch dates; they are fixed by the test.

### One-life result

[All segments](../development/results/quiet/life.csv). Lifetime reward
per encounter: **1.1511 pairs**, 1.1219 exact, 1.0491 single and .9920
previous. Paired differences: +.0292 (SE .0041) vs exact, +.1020
(.0051) vs single and +.1591 (.0066) vs previous. Higher on 21/24,
24/24 and 24/24 respective tapes. The two-action encounters can pay
twice. This is not a percentage or a per-action score.

The pair-aware controller chose correctly on 95.4% of post-reversal
routes and used 99.9% of purchased answers correctly in the new
departure combinations. But it bought 42.3% of the initially useless
offers, and after the direct preference reversed it picked the better
immediate action only 62.5% of the time (94.5% before). Different
roles still have distinct sensory frame sets. This does not establish
general perception or robust adaptation to an arbitrary task switch.

```sh
python -m eval.scripts.quiet_life --read results/quiet/life.csv
python -m eval.scripts.quiet_life --workers 3 --save /tmp/fresh-life.csv
```

## Could simple counters do the same thing?

[Matched simplification](../development/eval/scripts/quiet_simple.py).
Retain exactly the same questions about departure bits, the acting
calculation, motion model and online weighting of questions. Within
each branch replace the ordinary expert and 32 response maps by just
four independent beta counts. Either retain the counts indefinitely
or discount by .995 per local visit. In either case draw from their
posteriors for the future comparison. No immediate samples. This
changes both prediction and the uncertainty feeding exploration.

After an excluded timing pilot, reuse all 24 two-feature and mixed-life
tapes plus the first 24 silent histories. Primary check: what remains
of the transfer advantage, and what is lost over a whole mixed life?
For XOR and gate count **only the novel** trips, as before. This is
a comparison against simpler memories inside the same planner, not a
comparison against all possible control algorithms.

### Counter results

[Saved comparison](../development/results/quiet/simple.csv). Mean
reward per trip or encounter; rightmost columns give full minus each
control (paired SE over tapes).

| Setting | Full | Counts | Decay | vs counts | vs decay |
|---|---:|---:|---:|---:|---:|
| XOR, novel | 1.4531 | 1.4622 | 1.4232 | -.0091 (.0090) | +.0299 (.0118) |
| Exception, novel | 1.4831 | 1.4818 | 1.4733 | +.0013 (.0093) | +.0098 (.0076) |
| No change | 1.1518 | 1.1563 | 1.1595 | -.0046 (.0068) | -.0077 (.0049) |
| Silent improvement | 1.2092 | 1.1675 | 1.1900 | +.0417 (.0089) | +.0192 (.0067) |
| Mixed life | 1.1511 | 1.1132 | 1.1181 | +.0379 (.0059) | +.0330 (.0055) |

**The 33 response alternatives were not needed for this transfer.**
Both simpler controls also ranked the right answer on every frozen
XOR and exceptional-input test. What they preserved was the ability
to compare different ways of grouping departures. Ordinary counts
even had a slightly higher observed return on novel XOR trips.

In the mixed stream, however, the full model beat static counts on
21/24 tapes and discounted counts on 20/24 (one tie). It also did
better on average in the silently improving place, but not in the
unchanged twin. This does not isolate a single explanation for why:
the models differ in generalization across response cells, revision
and exploration. Keep the controls. Do not count transfer alone as a
reason to maintain 33 alternatives.

```sh
python -m eval.scripts.quiet_simple --read results/quiet/simple.csv
python -m eval.scripts.quiet_simple --workers 3 --save /tmp/fresh-simple.csv
```

## Next decision

Before adding more questions, revisit the 62.5% immediate reversal.
Can prediction errors on direct actions justify revising an ordinary
payoff estimate, without erasing a useful delayed response or chasing
random misses? Compare against simple updating counts, including
unchanged noisy twins, and then retest the same mixed stream.
