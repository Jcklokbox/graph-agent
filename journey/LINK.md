# Can one controller keep both skills?

Pre-commit the integration test before opening any new scores. The route
ledger by itself improved the old tunnel but threw away useful sensor and
cue behavior. Do not use the world's name, supply the trip boundary, or
give either internal estimate a counterfactual payment.

## Controller

**LinkedAgent** combines the 5654bc7 parent prediction and a *tentative*
route estimate. Both are issued before feedback. Both learn from the
same single choice actually sent. The approach was screened only on
open earlier transfer rows and development roads.

The route has a prior head start (9:1 instead of 1:9) when historical
choices predict which readings will be visited. Compare evidence of
a later payment that depends on the departure with evidence for the
immediate response. Strong contrary evidence can outweigh the hint in
either direction. The evidence is predictive, approximate and overlapping,
not a statistical proof of causation. The odds reuse the existing route
support threshold, not one per scenario. There is one fixed candidate.
Do not change it or promote a removal if this fails.

Compare against the earlier full parent and route specialist, plus a
discounted excess notebook, an immediate paid notebook, an adaptive
first-return lag notebook and sensor projection alone. Also measure
**thin**: the same new decision with only the parent's sensor projection,
without its added cue or site mechanisms. This is a diagnostic against
unnecessary complexity, not a second submission. Report its cost and
whether the full version proves any advantage over it.

## Independent assignments

Three fresh populations: west (two choices, 288 ticks, one coin),
south (three choices, 336 ticks, average of two coins), north (four
choices, 408 ticks, average of three coins). Thirty-two new independent
bundles per population. No data from the paid-route test are used in
the estimates. Every paid tick, including waiting, stays in the total.

- Cash: stationary irrelevant noise, a two-bit contrast changing the
  mapping of commands, or a contrast changing only the price of the
  incumbent. The alternative can improve without harming the incumbent.
- Travel: fresh scramble, ferry and rotor worlds from the previous
  registered generator. The old scores are not reused.
- Street: a journey to an observable destination plus a separate
  counter where another choice pays immediately. From one to three
  counter transactions occur per journey, and some are *inside* the
  delay between a departure and its bill. Counter and road have
  independent action mappings. Some counter readings swap the local
  offerings. The learner receives no phase, purpose, or boundary.
  Run the same street, decisions seeded identically, in four versions:
  no change, road only, counter only and both. The three comparisons
  reuse the unaltered life. They count as **one** bundle, not three
  independent samples. For each intervention measure the percentage
  point change in the use of each formerly low option relative to its
  use in the corresponding stable life on the same post-cut period.
  The road contracts on departure; a later payment cannot change the
  terms of a trip already in progress.

All three groups have equal weight. Within each group, average the three
pairs, each half unchanged and half changed. Thus the unchanged street
has weight one half in that group and each intervention one sixth.
Exactly 16 actual lives per bundle and controller, not 18.
The unit for errors is the complete matched bundle. Pair before
computing variance, estimate separately for each population and
propagate through their equal mean. Report ordinary two-standard-error
ranges; use three errors for the gates below. No exact coverage claim.

## Decision

- Beat every fixed rival on the overall paid mean in all three
  populations with pooled lower margin above zero. Against each,
  also require positive expected reward difference on the moves
  actually used and positive observed difference in changed tails.
  On unchanged lives and their tails, lower margins must exceed -1
  point/100. Do not hide a loss to one rival inside a composite score.
- Preserve the parent's cash total, the route specialist's travel total,
  and both on the interleaved street (lower margins above -1 for each).
  This tests retention, not superiority within every group.
- When exactly one service changes on the street, require its response's
  three-error lower end to exceed the larger absolute end of the other
  response's two-error range, in both directions. A policy that starts
  checking everything more often should not qualify just for doing so.
- A miss in any gate is a partial answer. Report the exact failure.
  Keep the parent and first route studies as separate, unmodified results.

Run `python3 -B -S -m journey.mix make new-folder` from the portable kit.
`verify` checks the paid tapes and summary, `sample` also repeats every
policy on the first bundle of each population, `repeat` repeats all.
