# When the same road changes value with a past event

**Status:** [the integrated experiment](TRANSFER.md) achieved 12/13
conditions after an earlier 9/12. No default or promotion. The separate
[sign study](RESULTS.md) met its 11 conditions. The research namespace
is opt-in. A direct demonstration of two matched lives is available with
`python -m occasion` (in this checkout, use `PYTHONPATH=development` with
the normal project dependencies). With the standalone evidence package
use `python3 -B -S -m occasion` or `python3 -B -S -m occasion --scores .`.
The latter reads the included receipts' summaries only.

## What ruled out the easy solutions?

A distinction the previous tests did not settle: recognizing which
control to use when a route is one service and a shop is another does
not establish remembering a sign *about the route itself*.

Cheap counterexample, not a qualification. From the standalone evidence
package run
`python3 -B -S -m occasion.start`. With eight seeds and 100 rounds:
a lantern changes, then comes a pause of random length. At an identical
fork each of two actions leads to its own destination after another
delay. In the control the preferred place is fixed. Otherwise it is
determined by the lantern, and the bill may be paid immediately on
selection or on entering or leaving the destination. No report tells
the controller where in time to look.

| Correct choices % | Now | Constant place | Enter | Leave |
|---|---:|---:|---:|---:|
| Linked | 52.1 | 94.9 | 51.4 | 48.8 |
| Revisit | 92.5 | 50.9 | 52.0 | 48.5 |
| Route | 50.8 | 97.5 | 50.0 | 48.2 |
| Last three distinct readings; bill now | 99.2 | 50.1 | 50.0 | 50.0 |
| Same, one change later | 49.9 | 49.8 | 90.4 | 49.9 |
| Same, two changes later | 49.9 | 99.0 | 49.9 | 99.0 |

The little notebook can do this with the right chosen delay. This is
not evidence that a complicated controller is needed. It is evidence
that the current combination is insufficient. Even the immediate cue
is lost when the action also reliably changes a later visit.

Development direction: try one local rule, without cues supplied.
For a recurrent reading, ask whether events *between its previous
two occurrences* change the relative payoff of actions in the next
excursion. Distinguish predicting a mark from predicting what to do
in light of the mark. Make the notebook competitive by letting it
infer the useful bill instead of telling a different story per world.
If the new mechanism cannot pay for itself on a quick comparison
against that notebook, do not make grand claims or run a big tournament.

Keep all earlier receipts and products fixed. Tests here are optional
research on a separate branch, not a moving qualification.

## Development record

The first gate is worth running: in the 36 exposed matched examples
(`occasion.pilot`, labels a, b, c; two seeds; six scenes), an unordered
history notebook earns 51.22 and an ordered prefix notebook 51.15 per
100 paid moves. An attempted fall-back to dense sensor projections
earned **50.98**. Do not keep it. The event rule by itself earns
**51.68**. For the first four kinds of problem it chooses the new best
arm under the affected sign 61% of the time, versus about 40% without
borrowing the same command's experience from the other sign. These are
tiny, exposed samples. No post-change intervention is made in the last
two scenes.

The active mechanism tests action-dependent credit against a competing
prediction that may see the same prior mark but no action. A predictable
payment is not automatically a consequence of choice. In the decoy
scene the command-independent bill is nearly a deterministic function
of the sign. Dropping the competing forecast reduces the pilot's
stable correct choices from 94.8% to 32.3%.

The compact implementation does not call the route, parent or combined
controller. It reuses the paid count update, discovery of a first
reading affected by motion and 32-tick trail. It deliberately gives up
generalization across current sensor subsets and destination sharing
across different starting points. This is not a new default.

## Additional descriptive checks

The source used to score and generate the trial remains frozen.
Two follow-ups were chosen while the worker was still computing and
before opening the score summary. They cannot change the qualification.

1. Reconcile observed gains as expected pre-change payment, stable tail,
   affected and other lamp on the changed tail, plus realized noise.
   Keep the exact same denominator. In the three-action settings
   separately describe contexts where the newly good option was also
   good under the other lamp versus poor in both. Compare the gain from
   falling back to the pooled action table, not the unpaired scores of
   two different data-generating processes.
2. Replay each stable life through the last opportunity before the cut.
   Make an independent copy *immediately before* the lamp. Present a
   different lamp to each copy. During the pause choices can differ, but
   measurements and pay are the same, and the fork has no indicator.
   Record whether both choices are right for their respective signs.
   Stop before the bill, discard both copies. This tests behavioral
   influence without giving a free observation to any scored learner.
   Compare the candidate, both history books and the earlier combined
   agent. The four methods may reach different histories; each paired
   intervention is from one identical state *within* its method.

A further diagnostic outside all gates, specified while the transfer
comparison was still running. The new best choice may be the old best
choice for the other sign. In that case always taking it could pass a
late check *without any memory*. Repeat the lamp intervention on the new
comparison at three points: just before the cutoff, and at the last
encounter in each of its two twins. Count both choices correct at each
time separately, at all three times together, and jointly with the strict
earned chain. Include the subset where the new winner is a third action
(80 matched pairs) and constant repetition cannot possibly pass. The
same pre-existing decision and compensation checks remain in force.
