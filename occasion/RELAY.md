# Can one controller keep all three skills?

A positive specialist score is not permission to change an agent. The
frozen OccasionAgent loses 9.55/100 on the old direct-pay service screen.
In development, using only direct sensor pooling where no motion is
obvious loses 4.46/100 on the old repeat-action task and 5.14/100 on the
old market. These are small exposed failures. They motivate one combined
candidate, not a contest between more settings of the same mechanism.

## One submission

CrossingAgent at 15e7958. Only one actual command goes to the world. The
original Revisit predictions, next-reading graph, entering/leaving pay
models and recurring excursion account all learn from the *same* command.
Use the original prediction unless an action predicts a different
reading later. If it predicts the immediately following reading and
incoming payments forecast better than outgoing ones, charge by
destination. But do not pool across earlier marks if distinguishing
them beats an equally informed no-action forecast. No pooled backoff in
the excursion account: earlier results favored the leaner variant on net
pay and preservation, potentially at a cost to prompt discovery.
The two log(9) checks and graph support threshold 0.9 are inherited
heuristics, not proven statistical cutoffs. No world identity or future
bill enters this policy.

## Fresh comparison

Reuse the original evaluators, **not** the scored schedules. 20 bundles in
each of three independently seeded strata. Each contains all three panels:

1. The original nine early-recheck families, with the ash, salt and loam
   settings but new labels mint, silt and linen.
2. The old direct, travel and interleaved-service tasks from west, south
   and north with bundle numbers 12000..12019. The same unchanged street
   supports the three changes; count that unchanged life once in the cost.
3. The four dynamic lamp families, each with a stable twin, namespace
   crossing-transfer:1 instead of occasion-v1, in reed, clay and dune.

No cross-life learning. A new policy instance per life, all decisions paid
including tests. Within each panel use the same equal weights as the
original test. Each panel contributes one third to the overall average,
not one third to the count of ticks. Compare against 5654bc7 Revisit,
the previous combined LinkedAgent, and OccasionAgent without changes.
Give an extra advantage to a relay of strong simpler baselines: tell
it the panel name, use the original Stack notebook on panel 1, the
direct sensor projections from the previous mixed comparison on
panel 2, and the ordered history notebook on panel 3. This relay is
called books: **not** evidence of a single notebook's transfer.
No choice within a panel is made using the score.

## Decision before opening the comparison

1. For each of the four competitors require positive overall paid
   differences in every stratum, positive overall lower end, positive
   mean expected pay difference and positive mean advantage in changed
   tails. Overall lower ends for stable pay and its post-cut tail above
   -1 point per hundred paid decisions.
2. Do not hide service losses. Require a lower end above -1 for earned
   on the earlier recheck tasks vs Revisit, separately on direct, travel
   and interleaved jobs vs Linked, and on conditional trips vs Occasion.
   In each such group also require mean differences above -1 in stable,
   expected, post-stable and post-improvement payments. Report individual
   tasks as well; this is not a claim that all single tasks are preserved.
3. Keep the same selective-lamp gate from PLAN.md: affected gain lower end
   above 20 percentage points, off-target magnitude plus three errors
   under 10, other hold lower end over two thirds. Report full-chain count
   and delay, not just the positive reward. For road-only and shop-only
   changes, the lower end of the intended effect must exceed the largest
   absolute endpoint of the other change's two-error range.

"Lower end" is the pooled mean minus three standard errors; pair within
bundle first, estimate independently by stratum, show mean and plus/minus
two errors. No exact statistical coverage or multiplicity guarantee.
A failed condition is a partial result. No retuning or substituting the
best specialist after opening the results. No change in installed defaults.
