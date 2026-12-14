# A remembered sign changes the value of the *same* trip

Freeze before observing the next 60 bundles. The previous service
comparison (`e7e8ff1`) asked whether two independent kinds of jobs
can be done on the same street. Here one job depends on the other.
The old demonstrations and tiny pilots are exposed. This comparison
uses fresh action maps, dates, schedules and reward draws.

## World

Three populations, 20 independent bundles per population. Two actions
and 120 opportunities in reed, three and 150 in clay and three and 180
in dune. Payoffs at the critical bill are a fixed reading, an average
of three independent coins or an average of two. Clay uses separate
potential draws per action. Sibling lives within a pair always share
the same precomputed draws. Binary readings are permuted anonymous
four-bit words, the reward slot is permuted and supplied. There are no
resets within a life. Every command including a detour or a wait uses
one paid tick. The schedule is independent of actions, but movement and
the controllable bill depend on the actual choice.

- A lamp takes one of two readings before a fork. One to four
  distractor observations intervene. At an **identical** fork, a
  different command pays best for each earlier lamp reading. The lamp
  is not an input to the policy on the fork tick.
- In separate families the important bill arrives on choosing, on
  entering the destination, or on leaving. In the latter, some route
  observations belong to the same alphabet as the approach. In a
  fourth family, lure, the fork itself also gives an almost perfectly
  predictable payment solely from the lamp. This money counts but is
  *not controlled* by the command. The command matters on leaving.
- Each family has an unchanged twin. In the other life only one
  lamp value changes the return of one initially poor option, without
  reducing the incumbent. In reed the new option was already good
  under the other lamp. In clay and dune this is true for even bundle
  numbers only; for odd bundles it is a third option. Thus finding
  one command to repeat regardless of lamp does not suffice in general.
  Update date between 40% and 60% of encounters. No hidden boundary
  or alternative outcome ever reaches the agent.
- Two additional wholly stable controls: a fixed best place regardless
  of lamp; a weather signal that raises every payment at destination
  without changing which command is best. Their scores are separate.
- The score of a bundle is the equal-weight mean of all four dynamic
  families, each averaging its unchanged and improving lives equally.
  Controls and individual families are reported separately. The
  independent unit is a complete bundle; use paired differences before
  computing variance. Estimate separately in each population, average
  the means equally and propagate the independent standard errors.
  Show plus/minus two standard errors, test lower ends at three. No
  exact confidence or multiplicity guarantee.

## Candidate and rivals

One **OccasionAgent**, as in `75d5025`. A previous reading between
visits can separate two sets of paid results. When judging if a command
predicts a bill, the competing no-command forecast can see those same
older readings. A separate positional notebook uses the last zero to
three distinct readings. A bag notebook can memorize the unordered set
instead. Both select among first, last, first three distinct entries
and exits, and clipped cumulative excess over 0.5. Both get the same
paid count update, backoff and exploration price. They are not told
which role each reading has. Compare also the frozen 5654bc7 parent and
the e7e8ff1 combined agent. The CLI calls them parent and linked.

The other five entries are diagnostic removals, not alternative submissions:
no mark, no conditional control, no backoff, four fixed alignments instead
of a motion-sensitive endpoint, no explicit age or evidence fading.
Report any advantage of a smaller variant. The old nine-family paid
recheck and the route-only results do **not** carry over to this model.

## Decision

For each of the four fixed opponents on the four paired families:
positive mean actual lifetime difference in each population, pooled lower
end above zero and positive pooled expected difference on the commands
really used. Lower margins above -1 reward/100 on the unchanged twins,
their post-cut tails, and the combined fully stable controls. Report
post-improvement rewards **separately**, even when lower than a rival's.
The latter is not a gate: a policy that never used the cue may already
be taking the action that works in both conditions, and may not have
earned any conditional skill.

Selective change: in post-cut periods, compare the previously poor
option's choice rate to its own unchanged twin. Lower end of the gain
when the changed lamp is present above 20 percentage points. Absolute
off-target mean plus three errors under 10 points. Continued correct
use of the unaffected lamp's old choice above two thirds at the lower
end. Also require positive lower margins over no-mark in the four
paired families and over no-conditional-control specifically on lure.

As a strict descriptive count, require the learner to have actually
seen the better and worse options under the affected lamp and observed
a higher sample mean for the old one before the cut. On the last 12
eligible encounters before and at the ends use at least two thirds
correct under each condition: old habit, held on the unchanged twin,
switched on the improved twin, retained the other lamp's old preference.
Also check in the first remaining third of eligible encounters. Count
every pair, not just the ones acquired initially. No minimum set on
this count; always report it.

A failed gate is a partial result. Do not change criteria, count an
ablation as the submission, or use these streams to tune it. This is
a targeted test of conditional credit, not an application release.
