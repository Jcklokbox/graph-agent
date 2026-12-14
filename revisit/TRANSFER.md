# Transfer check: extra actions, bounded rewards, real travel

A separate claim from Revisit 1.0. Freeze the optional package code
from branch research/revisit-core, commit 3f3f4b33364a07ccd260291ccfcf0fa84d904641.
No other actor may replace it in this comparison. Use the level of code
the person can actually call: graph_agent.revisit.RevisitAgent, plus
the standard graph_agent.Agent if the quick stage warrants its cost.
Both get the same three anonymous signals, a randomly located reward
coordinate, and K action labels. No automatic change to the default.

**Decision before results.** A positive transfer result requires ≥0.5
extra lifetime rewards/100 over each fixed simple notebook, a positive
mean in each of the 3- and 4-action populations, a positive paired
lower bound on lifetime reward, positive post-improvement gain, and
unchanged-world lower bounds above −1 both over life and after the
boundary. Estimates are equal means over the nine families, both
branches, and two populations. Each independent bundle contains one
pair of each family. Use the two stratified sample variances of the 32
paired bundle means for SE, ±2 SE for descriptive intervals and
−3.5 SE for lower bounds. Report absolute losses against individual
notebooks by family even if the combined gate passes. No claim of
statistical generalization to arbitrary environments.

If the simple comparison fails, do not pay for the expensive default
comparison in this protocol. If it passes, run the *unchanged* installed
controller on these same schedules using the same success rule.
A skip or interrupted run means no such claim. The older binary
prototypes have only two action labels and cannot enter this check.

**Competitors** (no selection per world). The same sensor projections
alone without history or control credit; pooled and exact-frame
notebooks with discounted inactive evidence (.95), active cap 32 and
.04√misses; the same exact-frame notebook with two-step returns;
the old two-step style table (α=.2, next weight .90, ε=.10);
the exact-frame notebook recording whole trips from one visit to
the next, both the average and the square-root-scaled excess over .5.
Include a no-clock ablation separately (no age premium or inactive
thinning). All estimates use only realized outcomes.

**Population.** 32 independent bundles for each of 3 and 4 actions.
Each uninterrupted life has 240 paid decisions. A concealed change
date is drawn uniformly from real steps 72…167 (zero based). Half the
bundles use one Bernoulli reward per choice; the others pay the mean
of three Bernoulli draws as **one** observation. Neither the mechanism
nor the probability is shown. One action and one outcome per actual
decision, including intermediate jobs and mistakes. Potential coins
are matched by action and time between policies. Randomize all output
labels, binary sensor permutations and polarities. Use a fresh hash
namespace and separate rehearsal tapes; no screening on outcome.

Ordinary incumbent .55–.76, challenger .10 to incumbent−.13,
extra options .08 to incumbent−.11, new good rate incumbent+.10 to
.985, continuous uniform. Only the challenger can improve; the
previously preferred action is not made worse.

* **plain**, **glare**: same payoff problem, either fixed sensors
  or fresh random distractors.
* **signal**: one of two incumbents specified by a current bit; the
  challenger is another distinct action. Only one randomly chosen
  condition can improve.
* **tariff**: a bit determines whether payment forfeited by testing
  is low (.40–.55) or high (.70–.80). Challenger and all extra
  options remain below the low rate at first; the challenger can
  later be best under both prices.
* **echo**: a paid cue, unrelated paid job and identical destination;
  the relevant bit comes from the earlier cue. As in signal only
  one condition changes.
* **path**, **tunnel**: a departure, optional fixed neutral intermediate
  stop (tunnel only), then a visually distinct destination paying for
  the departure irrespective of the next action. Cut applies to
  departures. No look-ahead across it. All non-terminal jobs pay .5 in
  expectation. One lost exploratory trip has its complete time cost.
* **ring**: the action moves the actor by a fixed offset modulo K,
  and the arrival pays. A single destination improves, but the
  action to get there depends on the actor's current position.
* **latch**: improvement is accessible only by taking the challenger
  directly after itself. A single isolated test is not informative.
  Continue counting the price of getting to that opportunity.

Show action use on changed and unchanged schedules and the first
informative test. Keep every bundle, including cases with no test or
no initial habit. Hold means the actual incumbent, not merely "not
the challenger". Outcomes and actions must reproduce in the chosen
world; histories must stay identical between paired worlds through
the first differing observation. No scores computed by assuming
another policy would have seen the same states at a different action.
