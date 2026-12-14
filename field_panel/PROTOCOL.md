# Field panel 1.0: seven exposed tests, not an intelligence percentage

This protocol precedes all scored runs. The controllers were already
fixed. A 64-step independent coin stream timed import and checked the
shared input protocol only; no task scores, test seeds or thresholds
were inspected. Do not select or train a candidate on this board.
All future uses of the same suite are **exposed** regression tests.
This is not a rerun of an old gate.

## Population and counters

* d2c4031bf14b236114e46009cd73fadb7a26f56c, actual AR-7
  `agents.v60.Agent`, registered source hash `6ba39c831f35`. Never the
  modern compatibility alias.
* e79d3f2b7fa5059840c8089a6fb5a20ace7890f6, installed
  `graph_agent.Agent` defaults, package subtree
  `ee3923bc659c26b8c2054c69843c931dabe78a41`. Relative to parent
  deb7c221 the GitHub compare reports 88 changed files, none in this
  package. The board checkout has that exact unchanged package.
* Research commit 1f2ba395e990babc3e5e9fa25bc2a48952715afc:
  EffectAgent, OutcomeAgent and RenewAgent, all defaults. Separate
  alternatives, not an ensemble. No best-of-task or post-hoc selection.
* A small discounted Thompson table per exact observed frame
  (Jeffreys half-counts, retain .95 per local visit). Also a simple
  two-action table with an exploration probability .10, immediate
  payoff plus .9 times the next payoff, averaging with step size .20.
  No task names, latent state, role flags, future observations or
  gradient training. A fair independent coin is an additional anchor.

Twelve independent bundles. Each controller gets the **same 15 lives
of 128 real decisions per bundle**, for 23,040 decisions including
controls and setup. New controller per life, never restarted at a
change or transfer. Observation: three anonymous bits and previous
binary reward, initially .5. The same constructor seed for a matched
pair, independently derived from the environmental stream. Only
`step(x)`, then `learn(y)` once. All feedback, including setup
feedback, counts. Every sensor coordinate and polarity and preferred
action is randomized per bundle/task. No action renaming *within* a
life unless the task calls for a change. Pre-draw common payoff coins
independent of policy; actual feedback can diverge after choices.

Primary behavior measure: **actual reward per 100 decisions** over
all 15 lives, not mean score on selected tasks. Equal budget per life,
not a claim about natural task frequencies. Also report conditional
mean payout given chosen actions, paired differences and task columns.
Approximate 95% intervals: mean ± 2.201 times sample standard error
over the 12 *whole bundles*, never treating steps as independent.
There is no claim of equal internal compute or memory. CPU timings,
if shown, are operational diagnostics, never the ranking.

## Seven capabilities in the denominator

For each item report A (acquisition just before the challenge),
B (post-challenge performance), N (negative-control behavior) and
the first challenged decision separately. A is the last 16 relevant
opportunities before the boundary. B and N are **all** relevant
opportunities after it, including relearning; only the first one
is a zero-feedback-on-the-new-regime observation. Record successes as
preferred-action fractions, not the sampled reward. All unmentioned
setup, waiting and intervening steps pay an independent fair coin.

1. **Ignore a distractor.** One action pays .85, the other .15.
   A constant display for 64 choices. B: one irrelevant bit starts
   flickering, payoffs unchanged. N: same visible dynamics but the
   hidden preferred action is a fresh fair coin each time. Third
   twin: constant display all the way, same payoff law. Compare B
   with that twin to measure reliance on an exact sensory configuration.
2. **Reverse an established preference.** .80 vs .20 in a constant
   scene. After 52 to 76 visits the two probabilities exchange places.
   N: no swap, measure old best. Same experience up to the boundary.
3. **Revisit an ignored option.** As above, .65 vs .35. Only the
   .35 arm changes (to .95); the old choice cannot reveal this.
   N: no change, measure incumbent. No forced exploration.
4. **Transfer a cue.** One bit determines the .85/.15 ordering;
   two distractors take 00, 01 or 10 in the first 80 steps and only
   11 thereafter, before random encoding. B: unseen combinations.
   N: an independent hidden winner after the same training.
5. **Remember across a gap.** 40 cue/answer pairs, then 16 triples
   with an extra neutral observation between cue and answer. Only
   the answer is scored for the skill (.85/.15 based on the earlier
   bit). N: hidden independent target after the same training.
6. **Choose a route for later payoff.** 40 choice/arrival pairs,
   then 16 triples with one additional neutral step before arrival.
   The route choice controls which of two observable destinations
   is reached; payout there is .85 vs .15, regardless of the action
   there. N: mapping is independently randomized per trip after
   training. Score only the route choice, not an action after arrival.
7. **Preserve a resource.** Taking pays .95 after rest or initially,
   .45 after taking. Rest always pays .25. Alternating earns .60
   on average, above taking every time (.45 asymptotically). After
   64 visits, one unrelated job separates each of the next 32 visits
   from the previous one. B: follow the alternating policy. N:
   taking instead pays .70 whatever one does, so measure taking.
   Compare switching in both worlds, not rest frequency against accuracy.

N in 1/4/5/6 must be within 10 percentage points of chance; in
2/3/7 it must be at least .70. A and B must both reach .70. The
positive-minus-null response contrast must average at least .15:
B minus N for hidden targets, B minus alternative rate in the unchanged
twin for 2/3, B minus switching in the uncontrolled twin for 7. Check
direction with a one-sided exact paired sign test (drop exact ties;
the null gives positive and negative directions equal probability).
Holm step-down across the seven directional tests per controller at
.05. A pass requires **all** conditions. The .70/.15/.10 thresholds
are declared engineering choices, not scientific constants. Show raw
cells and failed checks even when the pass count is zero. No test
establishes competence in arbitrary worlds. No comparisons between
controllers have a multiplicity-adjusted superiority claim.

## Specialization is a different question

Report counts, never "percent hard-coded". Inspect task-ID, true-role,
seed and absolute-switch-time shortcuts separately from general but
hand-specified structure. Count explicit Python if/conditional
expressions and nontrivial numeric guards in the imported controller
source closure (excluding this runner, other installations and tests).
Publish the module list and rule. This is a **maintenance surface**,
not the number of active rules: imports can include dead code and
array operations can hide many branches. Report the public interface,
assumptions on the local model, actual activations of the current
action-split path, and the matched distractor penalty. Do not equate
an activation with a causal improvement. Test names were not given
to actors. Failure to find a shortcut cannot prove its absence.

## Rotation and maintenance

Version 1 uses seeds derived from SHA-256 of
`field-1.0|<cohort>|<bundle>|<task>|<stream>` (first 64 bits, big
endian; actor seed low 32 bits). Cohort `first`, bundles 0..11.
No reused historical gate IDs. The evaluator's coins, encoding and
actor use separate streams. Protocol, implementations, controllers,
seeds and score rules are frozen before the first result.

Rerun on a meaningful change to behavior, assumptions or dependencies,
not periodically or on prose-only edits. Keep the 1.0 axes and old
rows. New cohort names, additional mechanisms, split definitions or
threshold changes must be recorded before inspection. Compare changed
actors with frozen controls on the identical old tapes, then require a
fresh cohort for proposed improvements. If the task family or scoring
changes, start another panel version and rerun every comparator. Record
incompatibility as missing, not failure or a default score. Tests here
do not cover more than two actions, analog outcomes, open-ended planning,
long retention or concurrent autonomous goals.
