# Which past experiences belong together?

**Local research. The installed controller is unchanged.** A learner gets
every delayed choice right in a test. Did it remember the first A, or
just the first thing that wasn't B? So far these were the same event.

From `development/` with the pinned Python dependencies:

```sh
python -m eval.scripts.recall_probe --prefix --example 1
python -m eval.scripts.read_discovery        # saved results, no new training
```

The sequence starts A:1, B:1, B:0, A:0. After 50 frames the question is
about the first A. The fitted tree prefers action 0, correctly. Now move
one existing neutral 0 from later in the sequence to the front:

| Reading | Reward estimate for action 0 | Action 1 | Prefers |
|---|---:|---:|---:|
| First non-B (fitted) | .227 | .773 | 1 |
| First A (alternative) | .712 | .379 | 0 |

Both trees cost 257.511 bits. The command checks they send **all 256
training attempts to identical leaves**. They disagree now. Section 5
uses one frame to split these explanations. On fresh layouts the ordinary
test passed 31/32 blocks, but the stricter one passed only **16/32**.
Moving one frame within 32 of 256 training episodes lifted that to **29/32**.
Even then the ordinary test stayed at 31/32.

This gives a way to ask a better question: where would explanations of
the same experience recommend **opposite actions**? Section 5 also tests
whether sampling there improves later choices.
Here the memory slots are given. The learner chooses which ones to read.

### What these experiments measure

A block randomizes anonymous binary sensors or payoffs. A strict pass
means **every** specified preference is right before feedback. For
reporting, gaps at most 1e-10 are ties. Actual actors have their own
tie-breaking rules. Probes from one snapshot are not independent trials.
These are exposed diagnostics, not a blind qualification. No historical
gate or T4 was opened.
For pre-score plans in this local branch use
`git show HASH:docs/DISCOVERY.md` with the short hashes below.

[Distinctions](../development/research/distinctions.py) compares whole
question trees, so asking a useless-looking question can tell it which
one to ask next. The shortest description wins:

- Stop or split on an unused sensor with both answers observed. Pay one
  bit for that choice plus log2(number of unused sensors) for a split.
- In each leaf choose one table or two action-specific tables (one bit).
  The next category c among K costs
  `-log2((count[c]+1/2)/(total+K/2))` using earlier counts only.
- Encode whether there is a time cut (one bit). A cut among n visits costs
  another `log2(n-1)` bits. Describe both sides and use the newer one now.

This grammar, not the winning questions, is supplied. Exact search stores
all attempts, refits before each choice, grows exponentially with sensor
count and permits only one time cut per leaf. Horizons are fixed. These
are separate mechanisms under test, not one agent solving every task.

## 1. Can an apparent rule be a shortcut?

[Previous probe](EVIDENCE.md#exposed-question-what-should-one-failed-expectation-change),
`085b47d`: reproduced 1,440 episodes and the summary byte for byte.
The installed agent tied on 8,348/8,640 late choices. The preselected
mixture passed 55/60 paired blocks. The new tree got 58 by choice, but
only **55 by strict preference**. Three lucky draws were not an advance.

[Direct test](../development/eval/scripts/distinction_probe.py), `71ac751`,
[2,880 episodes](../development/results/discovery/direct.csv). Ten free
policies, six bits, 192 trials, .8/.2 rewards except fair noise. Probe all
32 unseen combinations. Require both a relation (`g XOR x`) and a selector
(`x if g else y`). Also test constant, cue and reversal at trial 128.
Training nuisances have even parity, test odd. Every one-bit training
neighbour thus has the right task bits.

| Policy | Both /48 | Reversal /48 | False stimulus effect on noise /48 | Reversal earnings, last 64 |
|---|---:|---:|---:|---:|
| Installed | 0 | 0 | 0 | .495 |
| Previous mixture | 0 | 48 | 8 | .670 |
| Last eight | 0 | 47 | 0 | .745 |
| Nearest neighbour | **43** | 0 | 48 | .277 |
| One global subset | 22 | 48 | 0 | .690 |
| At most one question | 0 | 48 | 0 | .695 |
| Two questions, no date | 41 | 1 | 0 | .248 |
| Two questions, dates | 40 | 48 | 0 | .695 |

Nearest won the primary count but failed every reversal. The dated tree
avoided false *conditional* choices on noise, yet favoured one action
in 20/48 and lost to flat .5 on mean squared error (.258 vs .250). Across
all trials in the five structured worlds the global subset even
out-earned the tree, .716 vs .706.

## 2. Can new evidence change the next choice of route?

[Routes](../development/research/routes.py) reclassifies past **observed**
arrivals using today's reward leaves. Predict the group reached with
the same question grammar. Compare immediate reward plus expected best
value there. Another step back, refine the groups with the shorter route
tree. No imagined outcome is recorded. Inspect `agent.last_plan` after
`agent.step(x)` for the actual pre-outcome numbers.

[Two steps](../development/eval/scripts/route_probe.py), `cc6b616`.
Action XOR cue XOR wiring identifies a food. Both initially pay .9.
After 128 trips sample foods directly 128 times, dropping one to .1.
Require all 16 fork preferences under *both* opposed devaluations. Food
identity uses one bit (plain) or two with uninformative marginals (woven).

- [Free](../development/results/discovery/routes.csv): Routes passed
  40/40 in both, no strict preference without devaluation. Nearest
  recorded arrivals with the same learned food values **also** passed.
  Independent next-bit forecasts got 40/40 plain, 0/40 woven.
- The installed agent passed 1/40 and 0/40 but explored much less. With
  [32 visits per cue/action](../development/results/discovery/matched.csv)
  it passed 0/40 in both, Routes 40/40. Exploration was not the sole
  difference. No history here reveals a secret change to the fork itself.

[Three steps](../development/eval/scripts/relay_probe.py), `2ceb291`,
[records](../development/results/discovery/relay.csv). A cached fork-to-food
association could pass the above. Add two rooms and an intermediate
marker. Relink only one room's markers to foods while preserving **all
actions and rewards** across swaps and no swap. Only then devalue one
food away from forks and markers. Require all 96 initial preferences.
This and the next study use common histories, not autonomous collection.

The three-question cap left the cue unasked: 16/32 unchanged, 0/32 under
either swap. A privileged cache passed every unchanged block and neither
swap. Updating a privileged link table, or predicting individual anonymous
bits, passed all 32.

[Crossed check](../development/eval/scripts/crossed_probe.py), `50e9eff`,
[records](../development/results/discovery/crossed.csv). Vary search
depth and whether unvisited combinations of learned groups receive
prior mass. Repeat the old diagnostic; also try **fresh** layouts masking
both marker and food identities with a further bit. Masked blocks require
192 preferences, with 128 or 256 samples per stage.

| Search / candidate arrivals | Literal /32 | Masked, 128 /32 | Masked, 256 /32 |
|---|---:|---:|---:|
| Capped / all or reached | 0 | 0 | 0 |
| Full / all | 32 | 0 | 32 |
| Full / reached | 32 | 32 | 32 |
| Full / reached, no dates | 0 | 0 | 0 |
| Full, independent bits | 32 | 0 | 0 |

One intersection proposed 29 groups but only 13 were reached: 14.5 vs
6.5 pseudo-observations per table. Full search on all groups tied on
5,632/6,144 masked probes at the lower sample size. More data removed
that bottleneck. Unvisited need not mean impossible.

## 3. Is a look worth its price?

[Costly signal](../development/eval/scripts/look_probe.py), `89e3760`.
Inspect or keep a .2 expected bonus, respond, then eat. A paid signal
guides the response, predicts food regardless of response, or says
nothing. After 160 trips at .9/.1, sample foods directly 160 times at
.9/.1, .8/.2 or .6/.4. Only the first two guide conditions beat skipping
(.7). Require 72 first preferences per block (3 worlds × 3 contrasts ×
8 nuisance settings). Frozen plan return integrates future cues and ties,
not a new rollout. Optimum .7333.

[Balanced evidence](../development/results/discovery/look.csv): 23/24,
22 also requiring both planned guide responses in every contrast. Always
declined forecasts and noise. On the same map committing before seeing the
signal always skipped. Without dates the learner overpaid when the guide
lost value. Neither control passed a block. Returns .7329, .7000, .7222.

Try `python -m eval.scripts.look_probe --example 0`. A guide worth .848
against .710 for skipping drops to .544 against .686. The preferred
responses to the cues still differ in the same direction. Information
still helps, just not enough to pay for it. Not every correct skip means
this: in block 11 the cue responses had actually reversed. In block 12
a late split attributed 8/8 vs 2/14 successes to an irrelevant action,
raising a food's estimated value to .944. The learner still paid.

[Free collection](../development/results/discovery/look_free.csv):
with the same opportunities but choosing all actions greedily, **1/24**
passed; frozen return .6947, below always skipping. In 22 guide layouts
it looked 9–26 times and failed the two-response check at every contrast.
The other two passed that check with 130 and 139 looks. Only the former
reliably stopped paying at the smallest contrast. Cause or effect?

[Exposure check](../development/eval/scripts/collection_probe.py), `f2c70a0`.
Same layouts, nested random sets of trips, response actions fixed.
At .8/.2 there are [two unavoidable blind spots](../development/tests/test_collection_probe.py):
never look, and a guide can be indistinguishable from an uncontrollable
forecast; always look, and a .2 vs .4 forgone bonus can go unnoticed.

[Varying exposure](../development/results/discovery/exposure.csv).
With 0, 20, 40, 80, 120, 140 or 160 looks the map passed **0, 0, 22,
24, 18, 9 and 0** blocks out of 24. Random sampling (69–92 looks)
passed 24/24 too, 23 including the responses. More looks are not always
better. This does not establish an optimum at 80.

For self-chosen actions (`b1df083`), add `sqrt(log(1+N)/(2*(1+n)))`
for n uses of an action in N comparable attempts. Apply that allowance once
using the current reward region and twice using the current arrival
region, or use exact stimulus matches for both. This heuristic never
switches off. We also evaluate the frozen plan without that allowance.

To check actual behavior, call `step` at the last arrival. If the actor
buys a guide, branch over all four equiprobable cue/distraction pairs,
call `learn` on that transition, then `step` with the full horizon and
original collection rule. Skipping is worth .7, a paid uncontrollable
signal .5. Continued return is expectation at one arrival, not a realized
reward or the eight-stimulus frozen calculation.

[Greedy](../development/results/discovery/greedy.csv),
[grouped](../development/results/discovery/grouped.csv) and
[exact](../development/results/discovery/exact.csv) counts.
A better plan did **not** make a better actor.

| Training policy | Paid /160 | Earned/trip | Frozen pass /24 | Still sampling /24 | Frozen EV | Continued EV |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 28.9 | .6703 | 1 | 1 | .6947 | **.6954** |
| Learned groups | 71.2 | .6597 | 17 | 0 | .7301 | .6630 |
| Exact stimulus | 73.4 | .6530 | **23** | 0 | **.7329** | .6586 |

The greedy replay reproduced all 216 original forecasts and inspection
counts. Out of 48 situations worth paying for at the actual arrival,
the actors bought 4, 26 and 15 guides respectively. They answered all
four possible cue/distraction pairs correctly in 4, 26 and 13 of those
purchases. Relative to greedy, the exact policy gained .0382 (paired
SE .0046) on the frozen plan but lost .0368 (.0107) in continuation.
The tasks have different evaluation rules; the difference of those
differences does **not** isolate the allowance.

**Which part caused the mistake?** In layout 0 with a useless signal and
.9/.1 food contrast, the grouped learner estimated that keeping the
bonus was better. Its decision at the actual arrival was the reverse:

| Action | Planned return | Sampling allowance | Score used |
|---|---:|---:|---:|
| Buy | .5118337 | .6447878 | **1.1566215** |
| Skip | .6943316 | .4622812 | 1.1566128 |

It had bought 54 times and skipped 106. Those counts appeared in both
the immediate and route tables. The allowance overturned a .1825 deficit
by less than .000009. This is a scored **pre-outcome decision**, not a
claim that buying a useless signal pays 1.16.

Post-hoc check: for each of the 144 forecast or noise branches, compare
the two first preferences at that *same* arrival with the same map.
Later choices cannot affect the payoff there. A strict skip-to-buy switch
costs .2 in expectation. Adding the allowance caused **63** such switches
with learned groups, **57** with exact stimuli. Neither showed any reverse
switch or tie. This isolates a first-choice cost at test, not the net
value of exploring over a lifetime.

### Was this just a bad moment to test an explorer?

[Continuation](../development/eval/scripts/continue_probe.py), `310379a`. A first
choice near the sampling threshold might be followed by many good ones.
Use the same 24 exposed layouts. Replay each training policy and direct
food experience. Continue from the true last arrival for **32** trips.
No reset, new training instruction or break in the step/learn cycle.
Keep the same payoff rates but draw fresh independent trips. Share cues,
hidden bits, distractions, food errors and bonus draws across policies
and contrasts within a layout. Neither a trip count nor the source of a
signal is given to the actor.

Primary: **actual** food plus bonus per trip, exact sampling minus greedy,
averaging all nine branches within each layout. The first actions were
already visible above, not the subsequent outcomes. Also compare the
first and later frequencies of paying for signals that cannot help.
For each sampling method, branch a copy with the same memory and random
state just before the first post-change action. Disable its allowance
from then on. This twin is a diagnostic with a privileged intervention
time, **not** a proposed autonomous stopping rule.

**Why not compare a realized score to .7333?** After seeing the first
14 matched layouts, I added two fixed policies to calibrate the actual
draws (post-hoc; no training or change to the actors). Never inspect:
.7000 in expectation, **.73003 realized** across the 24 layouts. Know
the payoff rates and the correct responses, buy a guide only at .9 or
.8: .7333 in expectation, **.76244 realized**. These were favorable
draws. The informed choice is optimal in expectation, not a ceiling
on an individual run.

[32-trip results](../development/results/discovery/continued.csv).
The unit for paired comparisons is a layout, not one of the 34,560 trips.
Paid percentages are only for uncontrollable forecasts and noise.

| Training and continuation | Earned/trip | Paid on trip 1 | Paid on trips 2–32 |
|---|---:|---:|---:|
| Greedy throughout | .72844 | 5.56% | 5.96% |
| Learned groups, keep allowance | .71528 | 43.75% | 23.90% |
| Learned groups, remove it | .75998 | 0% | .02% |
| Exact stimulus, keep allowance | .68938 | 39.58% | 37.50% |
| Exact stimulus, remove it | .75969 | 0% | .81% |

**The first mistake persisted.** Exact sampling earned .03906 less per
trip than greedy (paired SE .00832, 3 wins and 21 losses). It lost to
its own off twin in **all 24 layouts**, by .07031 (.00736) on average.
That twin beat never inspecting by .02966 (.00538). It kept learning
from every outcome. The grouped actor also lost to its off twin, by
.04470 (.00586); its deficit against greedy was less clear, .01317
(.00986). The comparison supports a cost of continuing this incentive
here, not how to stop it autonomously.

Did the favorable switch repay the earlier cost? Post-hoc, add
`train_reward` to the number of ones in `rewards`. The direct food
samples between phases have the same total for everyone. Exact
sampling earned 104.49 vs greedy's 107.25 in 160 training trips. Even
the off twin recovered only 1.00 of that 2.76 deficit in the next 32.
The observed net difference was −1.76 total rewards (paired SE .99).
Better later decisions are not evidence of higher cumulative earnings.

## 4. Can it choose which experience to collect?

A useful cue need not teach a new rule. Here offer one free observation
whose only value is to improve a later choice. This is a separate
stationary learner, not an add-on to Routes.

[Inquiry](../development/research/inquiry.py) keeps alternative
trees, not just the shortest one. At each node stop or ask a uniform
unused question with equal probability; always stop after two questions.
Leaves share or separate action probabilities with equal prior weight.
Use Beta(1/2,1/2) priors. Weight each tree by prior times evidence.

Write `m(j) = E[p(j)]` and `J(i,j) = E[p(i)p(j)]` for two distinct
trials. After sampling i, expected best future payoff averaged over the
two answers is `max_j J(i,j) + max_j (m(j) - J(i,j))`. The two maxima may
choose different actions. Subtract the current best and average over final
stimuli. If neither answer changes a decision, information can be worth
zero despite uncertainty. This [knowledge-gradient objective](https://pubsonline.informs.org/doi/10.1287/ijoc.1080.0314)
uses binary feedback and mixtures of trees here. Tests explicitly refit
both answers and enumerate a one-bit prior using exact fractions.

**A strict preference need not be evidence** (`621cb15`, run
`python -m eval.scripts.inquiry_probe --aliases`). Pay for matching A
or B. For 32 attempts they always agree; both actions have equal exposure.
On conflict, swapping the two wires flips the shortest tree's answer.
Averaging trees gives a tie **until a wire is duplicated**: then the
copied cue wins. The prior changed, not the physical evidence.

The `!` is a witness. At any node [same_partitions](../development/research/distinctions.py)
can substitute a sensor agreeing on *every row reaching that node*, also
allowing inverted answers with exchanged branches. Both models send old
trials to identical leaves at identical cost but vote oppositely now.
[The local test](../development/tests/test_distinctions.py) works without
a global duplicate. No `!` does not prove the choice is grounded.

Inquiry values a conflict at .0825, an agreement at .0007 on the original
two wires. Try action 0 at A=0, B=1. In this noiseless example either
answer suffices for both methods to pick correctly, even at the unseen
mirror conflict, under all four wirings.

[One sample](../development/eval/scripts/inquiry_probe.py), `c7b3b42`,
[records](../development/results/discovery/inquiry.csv). After 16 random
trials on four bits, separately offer all 120 pairs of stimuli. Choose
where and which action to try. The scorer integrates both answers and
all 16 future stimuli using hidden rates. The yoked control uses the
chosen action at a random location. Same decoder and budget throughout.

Primary mean over selector, two-bit parity and cues useful in half
the contexts, 512 blocks. Expected reward before sampling: .56470.

| Selection | Choice value | Yoked | Random | Least tried | Outcome uncertainty | Payoff variance | Greedy | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Increment | .00899 | .00583 | .00503 | .00594 | .00330 | .00451 | .00393 | .02604 |

Choice minus yoking: **+.00316** (paired Monte Carlo SE .00026). Oracle
knows the best sample for this mandatory update. In 526/1,536 primary
world-blocks the extra sample actually reduced expected payoff. Nonnegative
value is guaranteed *in the model*, not in an arbitrary world. On three-bit
parity Inquiry gained only .00088. Try `inquiry_probe --example 0` for
a confidently backwards forecast.

[Post-hoc contrast](../development/results/discovery/conflicts.csv),
`ea180c3`: on 29,612 of 184,320 primary menus every maximally uncertain
trial would leave all preferences unchanged after either result, while
a different trial had positive predicted value. Uncertainty gained zero
**by construction**. Actual mean gains: choice value .02001, least tried
.01042, global prediction improvement .00956, random .00776. The filter
used only beliefs, not hidden outcomes; the menus are still dependent.

[Repeated collection](../development/eval/scripts/budget_probe.py),
`424be89`: fresh layouts 512–767, start empty. Each trial offers two
stimuli. Choose one and take one action; keep its result. Yoking replays
the chooser's whole action schedule at random locations. The assigned
control instead chooses actions from its own history at those same random
locations. Test at trial 32 (primary) and 64 (secondary). The prediction
control uses the same posterior to reduce mean squared error over
**all** predictions: score i by the mean over j of
`cov(p(i),p(j))^2 / (m(i) * (1-m(i)))`. No selector knows its budget.

[Repeated-sampling results](../development/results/discovery/budget.csv).
Values are expected reward per test choice, except for actual reward
per training trial. Mean of the three primary worlds. The ideal test
return with known payoffs is .7500, chance .5000.

| Selector | Test after 32 | Earned in 32 | Test after 64 | Earned in 64 |
|---|---:|---:|---:|---:|
| Decision value | .6474 | .5050 | .7074 | .5000 |
| Yoked actions | .6284 | .4984 | .6948 | .4983 |
| Random | .6243 | .4993 | .6983 | .4983 |
| Least tried | .6316 | .5042 | .7009 | .5024 |
| Prediction | .6148 | .4967 | .6817 | .4990 |
| Greedy | .5898 | .5878 | .6451 | .6350 |
| Random locations, adaptive actions | .6258 | .4953 | .6944 | .4989 |

At 32 trials the gain over yoking was .0190 (paired SE .0039). Against
adaptive actions at assigned locations (`b1df083`) it was .0216
(SE .0041): 149 blocks ahead, 17 tied, 90 behind. The six original
histories are unchanged; `--original` replays just those selectors.

Better decisions did not mean better probability estimates. Least tried
had slightly lower squared error (.0637 vs .0647). Its decision gap also
narrowed from .0158 (SE .0043) to .0064 (SE .0032) at 64 trials. Under
three-bit parity the decision-value policy still earned only .5050 in
the final test. While collecting data, greedy earned far more.
Choosing informative trials is not a complete life strategy.

**When does better information repay the missed food?** Here the
training task offers two locations but the test assigns one. For the
32-sample means, the cost versus greedy was 2.650 actual rewards.
With the policies frozen, each further assigned decision is worth
+.05757 in expectation. At those rates it takes about 46 decisions to
break even. This is a ratio of means, not a learned stopping time.

[Post-hoc check](../development/eval/scripts/price_budget.py): remove
that change of task. Reconstruct the *same* 3,072 saved histories for
decision-value sampling and greedy, the three primary worlds and both
budgets. Require identical training earnings and reproduce the old
expected payoff and squared error. Now let either frozen model take its
highest-rated action at either location, averaging uniformly over all
120 pairs and all tied options. Compare per-test advantage with the
assigned case at 32 training trials. Also add the actual training
earnings to H expected test earnings, H = one or two training lengths.
Repeat at 64 as a secondary comparison. No further learning.

The free menu helped **both**, but it helped greedy more. After 32
samples the expected test returns moved from .64736 vs .58979 to
.67157 vs .65327. The advantage shrank by .03927 (paired SE .00235).
The same memories supported both readouts (`8d4dcd0`).

| Samples | Future choices | Gain per choice | Net after H = samples | Net after H = twice samples |
|---:|---|---:|---:|---:|
| 32 | Assigned | .05757 | −.81 | **+1.03** |
| 32 | Free menu | .01829 | −2.06 | **−1.48** |
| 64 | Assigned | .06226 | −4.65 | −.67 |
| 64 | Free menu | .02325 | −7.15 | −5.66 |

Net is in total rewards, decision-value minus greedy. For the two bold
entries the paired SEs were .33 and .31 over 256 layouts, not 368,640
independent test menus. With 64 training samples the initial debt was
8.639. These numbers do not predict a lifetime of continued learning.

## 5. Which memory should answer a later question?

[Delayed question](../development/eval/scripts/recall_probe.py), `1e68b93`.
The same stationary two-question search gets one or both [memory banks](../development/research/traces.py)
of 56 bits each. One holds 14 recent four-bit frames. The other holds
the first and latest three remaining bits when each single-bit condition
held, plus presence flags. Every candidate memory is written. Labels are
for the reader. This tests what to **read**, not what to store.

Two marked events each occur twice. The final question selects an early
occurrence of one or a late occurrence of the other. In another world
with identical stimuli and actions, reward depends on a time slot three
or four frames back. Exchange payloads inside an event pair: unordered
counts and the long-delay window are unchanged. Exchange the time-slot
payloads: all event endpoints are unchanged instead. Correct decisions
flip only in the relevant world.

Explicit trial starts, one decision, .8/.2 payoffs, one of each action
per pattern by trial 256. Require all 512 preferences across both worlds
and check the names of the selected traces at 256 training trials
(primary) and 128 (secondary). Histories have 10–14 frames
during training, 50 in the long test and 12 in the short control.

[Recall records](../development/results/discovery/recall.csv).
At 256 trials the window solved 32/32 clock and 0/32 event blocks; the
event bank solved 32/32 event and 0/32 clock. With both, **31/32** passed
both long-delay tasks, but only **18/32** used both intended readouts.
Block 15 tied throughout the event probes. At 128 trials only 4/32
passed both tasks and just two also named the intended traces.

In 13 successful fits a different register answered the early question:
the first A had always been the first non-B, and conversely.

**Prefix stress** (`a546756`, `recall_probe --prefix`). Move an existing
neutral frame of payload 0 or 1 ahead of the events in every long test.
This preserves the length, all frame counts, final 14 frames, question,
correct answer and even the order of the four events. The two early
registers can now disagree. Refit the original combined-bank study at
256 trials, then record both choices and opposite-vote witnesses.

The original 32 layouts are a diagnosis. On 32 **fresh** layouts (32–63)
compare the original experience with moving one random neutral frame
in each of 32 random eligible training sequences. Keep the action, payoff
and all frames of every trial. No retraining on probe outcomes. Primary:
all 1,536 preferences per layout (two worlds, three test orders including
unmodified, 256 probes). Also count literal question matches and the
presence of even one opposite-vote witness. This tests the availability
of a contrast, not the ability to arrange it autonomously.

[Frame-order results](../development/results/discovery/prefix.csv).
Every pass on all variants also named the intended registers.

| Layouts | Training trials reordered | Original only | All orders | Any opposing witness |
|---|---:|---:|---:|---:|
| Original | 0 | 31/32 | 18/32 | 31/32 |
| Fresh | 0 | 31/32 | 16/32 | 31/32 |
| Same fresh | 32 | 31/32 | **29/32** | 0/32 |

Fifteen blocks recovered, two regressed. The ordinary score did not
budge. Before adding contrasts, all 1,920 wrong strict event preferences
on the fresh layouts were disputed, but so were 2,048 right ones. A
witness shows ambiguity, not which answer is right.

Afterwards 256 wrong strict preferences remained **without** a witness.
Of 32 moved training sequences the median number actually distinguishing
the early readings was eight. In blocks 40 and 50 only four and five
respectively did so. Two of four and three of five payoffs were reversed
by noise: the unintended reading won by 1.12 and 2.61 bits. Block 52
still tied on one branch in both worlds.

### Can the learner pick the revealing contrast?

[Paired queries](../development/eval/scripts/contrast_probe.py), `d47cd6c`,
fresh layouts 64–127. Now both questions ask for early readings. The first
marked event and first absence of the opposite marker coincide during
all 256 initial trials. Offer eight pairs of anonymous traces before
any new feedback. One common random action per pair; choose which trace
to sample. The witness selector prefers a trace with opposing strict
votes. Controls: random (primary), greatest distance to its nearest
training trace (Hamming), or highest predicted outcome variance. Share
tie draws. Refit the unchanged stationary tree after all eight answers.

The hidden rule is not always one of the proposed trees. For one marker
the source is fixed; for the other the source is chosen by a fresh fair
coin each trial. A disagreement there has no reliable resolution. Cross
both stable markers and both fixed sources on the same initial experience
and menus; reward is still .8/.2. Vary where the neutral frame occurs.
Test different event orders and longer delays than in the menus. Split
on the parity of two nuisance clock slots and check that **no full test
trace** has been visited or offered. Even the 14-frame window together
with the final question leaves both readings exactly balanced.

Primary: expected test payoff on 2,048 sequences, integrated over reward
noise and the volatile source. Compare within each layout, averaging the
four worlds before computing paired Monte Carlo errors. Ceiling .74375.
If disagreement fails to beat random sampling, it has not shown useful
selection here; if novelty matches it, no special criterion is needed.
The menus are supplied: choosing feedback, not inventing an experiment.

[Selection results](../development/results/discovery/contrast.csv).
Initial expected test payoff .68311. Of 512 menus, 198 had neither
reading in conflict, 245 had a conflict on one side and 69 on both.
In the 245 menus with just one conflict the witness rule picked it 240
times; the random policy picked it 119 times.

| How to choose | Informative trials /8 | Test payoff | Witness minus this policy (paired SE) |
|---|---:|---:|---:|
| Opposing votes | **2.414** | **.72046** | |
| Random side | 1.469 | .71299 | +.00747 (.00236) |
| Novelty | 1.727 | .71262 | +.00784 (.00318) |
| Outcome uncertainty | 1.516 | .71255 | +.00791 (.00290) |

Only a disagreement on the stable marker counts as informative. Against
random sampling the witness rule won 17 layouts, tied 43 and lost four.
The whole mean difference came from the **384/2,048** test cases with a
stable but disputed answer: 80.21% correct instead of 73.57%. Neither
tied there. The gap in expected payoff is thus
`384/2048 * (.8-.2) * (.8021-.7357)`. On 1,280 agreements the policies
had the same mean return. On 384 volatile disputes neither can beat .5
in expectation. These are 64 paired layouts, not millions of independent
experiments.

**What if the inputs alone reveal which one to try?** A secondary check
on these same exposed layouts (`contrast_probe --relevance`) adds two
controls. Count broken pairs of nonconstant sensor columns that always
agreed or always disagreed during training. Prefer more violations,
without consulting actions, rewards or the learned tree. Also run the
witness method after shuffling its original rewards within each action.
Only the **selector** sees shuffled payoffs. Every final readout uses
the original tape plus its own eight real answers. Average four shuffles
within each layout. Keep the same side draws. Report the two paired
differences in expected test payoff; compare the first four selectors
byte for byte with `782a9ad`. A match by a reward-blind rule would weaken
the interpretation that learning which decisions matter was useful.

With these controls (`5ed6885`), all 1,024 original records still match
byte for byte. The reward-blind rule chose the unique conflict in 211
of 245 menus. It got 2.188 informative trials and .71650 payoff. The
witness advantage shrank to **+.00396** (paired SE .00201; 9 wins, 52
ties, 3 losses). Input correlations alone explain a substantial part of
the original gap. Shuffling gave .71299: all 2,048 side choices reverted
to the shared random side. The selector uses reward information; that
is not yet compelling evidence that it outperforms the simpler rule.

For a concrete case, run `contrast_probe --relevance --example 1`.
Menu 5 breaks five sensor pairs **on each side**. Four are old clock
slots. On the left the fifth concerns the memory read by this question;
the two possible readings vote 0 and 1. On the right it concerns the
other question; both readings here vote 0. Only the left is diagnostic
if that marker is stable. Yet the two policies tie in this layout after
all eight answers. Try `--example 9`, menu 6, for the reverse failure:
a flat fit has no competing votes to expose. The random side misses a
conflict that the two broken sensor pairs on the left reveal.

**One fresh comparison.** Keep the same world, eight menus, trace
grammar, readout and rules. On the next 256 new layouts (IDs 128–383,
`contrast_probe --fresh`), the primary quantity is the paired difference
in expected test payoff between opposing votes and broken sensor pairs.
Report its layout-level SE and wins/ties/losses. The difference from
random sampling and accuracy on stable disagreements (ties count half)
are secondary. No retry or tuning. This checks repeatability within the
generator, not new tasks.

[Fresh results](../development/results/discovery/fresh.csv),
`9b3472a`. Before feedback the mean was .68274. After eight answers:

| Selector | Informative /8 | Strictly right on stable disputes | Tied there | Expected payoff |
|---|---:|---:|---:|---:|
| Opposing votes | 2.422 | 79.12% | 2.54% | .71705 |
| Broken pairs | 2.209 | 76.68% | 2.73% | .71405 |
| Random side | 1.547 | 72.27% | 2.54% | .70940 |

Only 940 of 2,048 menus put a conflict on one side alone. The three
rules chose that side 936, 827 and 452 times respectively. Half of the
markers are volatile, so a conflict does not guarantee a useful answer.
Counting a tie as half correct gives 80.39%, 78.04% and 73.54%.
The witness gain over broken pairs was **+.00300** (paired SE .00105):
34 layouts won, 207 tied and 15 lost. Against random sampling it was
+.00765 (.00137), 75/160/21. The stronger control left about **three
extra rewards per thousand** expected test choices in this setting.
Of the .00300, .00264 comes from the stable disputes. The remaining
.00037 comes from a single layout's agreements.

Was the gain local to the original conflict? Post-hoc, reconstruct the
initial tree for each layout. Mark a held-out trace if `same_partitions`
could vote both ways **before** the eight answers. That covered 36.55%
of traces and contributed +.00253 of the overall +.00300 versus broken
pairs. The remaining 63.45% contributed +.00048, all in just one
layout. Outside that same conflict set the contribution versus random
was −.00005. These are contributions to the whole mean, not conditional
accuracies. Resolving local ambiguity suffices as an explanation; the
result does not establish recovery of a general causal rule.

## What is worth keeping?

I would keep the **diagnostic**, not replace the installed agent. A pair
of opposite votes with exactly the same fit shows that the observations
so far cannot discriminate those readings. That does not say which is
right. Not finding such a pair is even less conclusive.

Before treating a change as useful in an acting controller, separate:

1. What can be inferred from identical experience? The route swaps and
   the two memory banks isolate that question.
2. Does the controller collect the required experience? A matched history
   and a freely chosen history can give nearly opposite verdicts.
3. Does it earn the benefit while still acting and learning? Stopping a
   bonus or giving a free test can change the ranking.

I would not turn every disagreement into a standing exploration bonus.
For any proposed experiment, name the later choice that either answer
could change, and count the reward forgone while asking. A useful
readout and a rule for when to use it are different results.

Each mechanism still needs a supplied input language and a time horizon.
The learners here use anonymous binary inputs and two actions and retain
the entire experience. The installed controller also accepts continuous
sensors, fractional rewards and more actions.

## Reproduce

From `development/`, each probe offers `--example 0` and a full replay:

```sh
python -m eval.scripts.distinction_probe --workers 4 --save /tmp/direct.csv
cmp /tmp/direct.csv results/discovery/direct.csv
```

Use a new output file. Replace `distinction_probe` with `route_probe`
(add `--matched` for common experience), `relay_probe`, `crossed_probe`,
`look_probe` (add `--free` for free collection), `collection_probe`
(add `--live greedy`, `--live grouped` or `--live exact`),
`inquiry_probe` (also `--conflicts`), `budget_probe`, `recall_probe`
(add `--prefix` to test reordered neutral frames), `contrast_probe`
(add `--relevance` for the full selection table or `--fresh` for the new
layouts), or `continue_probe` (optional `--policy exact`).

Use `python -m eval.scripts.price_budget` to revalue the saved histories.

For a quick check **before** a long run, keep all three worlds and
contrasts in one layout. Rows appear as decisions finish, not only
at the end. This is a preview, never a 24-layout verdict:

```sh
python -m eval.scripts.collection_probe --live grouped --tabulated --example 0
```

Add `--tabulated` to `look_probe`, `collection_probe` or `continue_probe` runs for a
compiled [second evaluation order](../development/research/tabulation.py). It prices each set
of sensor questions in two scans, choosing children before parents. Up
to eight sensors only; dense tables cost O(4^width). The reference still
recovers each selected leaf's counts and time cut. This does not change
the search space or make storage bounded. For the original door question,
use `python -m eval.scripts.distinction_probe --doors`.

The distinction between reward and link changes has a precedent in
[Momennejad et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6941356/).
Instrumental use is distinct from [preferring early information for its
own sake](https://pubmed.ncbi.nlm.nih.gov/30648613/). These are conceptual
comparisons, not replications or biological claims.
