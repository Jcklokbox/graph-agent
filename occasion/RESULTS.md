# At one fork, a sign can change what to do

A previous controller could recheck a road and a nearby shop independently.
That did not establish that it could use a remembered sign to change its
choice *on the same road*. Its own sign-specific and irrelevant choices rose
almost equally (+35.79 and +36.81 percentage points). The new policy's
increased by +51.11 and +2.41. A large response on the wrong sign is bad.

## Frozen result

The submission is OccasionAgent, unchanged since 75d5025. Commit dda29fe
freezes the competing forecasts, environments, and 11 decision rules in
[PLAN.md](PLAN.md). All 11 passed. There are 60 independent bundles in three
populations, 240 matched pairs and 120 additional stable lives per strategy.
Each of ten strategies paid for 666,708 moves, including travel, waiting and
experiments. The 6,667,080 moves are **not** independent samples.

| Method | Paid / 100 | New option: gain with right sign, pp | Wrong sign, pp | Whole chain / 240 |
|---|---:|---:|---:|---:|
| Occasion | 51.194 | +51.11 | +2.41 | 115 |
| Ordered history notebook | 50.355 | +27.00 | +15.99 | 21 |
| Bag history notebook | 50.333 | +28.83 | +15.81 | 31 |
| Previous combined, Linked | 49.541 | +35.79 | +36.81 | 11 |
| Original Revisit | 49.245 | +8.50 | +4.53 | 9 |
| Diagnostic: no backoff | 51.223 | +51.29 | +0.37 | 95 |

First column: equally weighted matched changing and unchanging lives
in each of four families. The second and third columns subtract each
policy's own unchanged twin after the private cutoff, not the old policy.
The last requires experiencing and learning the former advantage, trying
the other option in time, keeping the old preference on the stable twin,
switching on the improved twin and preserving the other sign. See the plan
for the exact count. **125/240 did not meet all these conditions**.

| Occasion minus... | Paid / 100 [mean ± 2 SE] | Unchanged | Unchanged tail | Changed tail | Stable controls |
|---|---:|---:|---:|---:|---:|
| Ordered | +0.838 [0.753, 0.924] | +0.937 | +1.349 | +0.932 | +0.106 |
| Bag | +0.861 [0.777, 0.944] | +0.956 | +1.264 | +0.875 | +0.185 |
| Linked | +1.653 [1.542, 1.763] | +2.208 | +2.861 | +0.627 | +0.358 |
| Revisit | +1.948 [1.849, 2.047] | +2.099 | +2.691 | +2.085 | +2.098 |

Versus the strongest history notebook: +0.312, +0.702 and +1.501 in
reed, clay and dune. No exact confidence or multiple-testing claim. An
informed chooser of the best expected payment at every opportunity
averages 52.525 in these worlds; most ticks pay independently of choice.
A policy with the same observations cannot see an untried improvement.

## What did it learn?

In a separate diagnostic, save the learner just before the last lamp
before the cutoff. Make two copies. Change only the lamp, keep the
intervening readings and pay fixed, stop at the identical fork before its
bill, and discard both copies. No branch teaches or pays the tested policy.
Each controller has its own training history, identical within its pair.

| Method | Both choices correct out of 240 |
|---|---:|
| Occasion | 194 (80.83% ± 4.89 pp) |
| Ordered | 105 |
| Bag | 97 |
| Linked | 2 |

This is a behavioral intervention, not a claim of a specific internal
representation. The policy stores recent readings between repeat visits,
compares several alignments of actions and payments, and asks if knowing
the action predicts more than a baseline allowed the same earlier mark.
Otherwise a bill predictable from a lamp, yet entirely uncontrollable, can
distract from the real choice. Removing the earlier mark costs 1.706 per
100 in the paired test. Removing the action-free control costs 0.499.

## Where the interpretation stops

- The win is not faster discovery overall: 11.69 eligible opportunities
  until the first test vs 6.83 for Ordered, with delays capped by the
  remaining opportunities. The new best option is actually chosen on
  56.32% of relevant later encounters; the old choice under the other
  condition is kept 91.37% of the time.
- Of +0.838 vs Ordered, +0.281 comes before the cut and +0.319 on stable
  tails. In changed tails the affected and unaffected lamp contribute
  +0.113 and +0.116, plus +0.009 realized noise overall. All contributions
  keep the whole-life denominator. Against Linked, affected changed tails
  alone contribute **−0.014**: repeating a newly good action regardless
  of sign can save time when its other use was good already.
- Simpler can be better. Without the pooled action backoff the policy
  earns **0.030 more** [0.004, 0.056] overall but completes fewer chains.
  In three-action habitats, sharing brings the first check forward 3.76
  chances when that command had been good elsewhere. If it was poor
  everywhere, sharing delays it 4.28 chances and costs 0.093/100. These
  diagnostics did not replace the preregistered policy.
- A cheap veto on nine already opened bundles of prior service tasks:
  direct 58.296 vs 67.844 for Linked, travel 55.568 vs 57.096 and combined
  53.007 vs 52.817. **Do not substitute this specialist for the general
  controller.** It does not share direct pay across partial sensor matches.
- Small recurrent alphabets, bounded payments, externally scheduled
  encounters, short delays, a 32-command trail, and a single sign suffice
  here. No broad transfer, human-level planning or unbounded memory claim.
  The default agent and its old measurements are unchanged.
