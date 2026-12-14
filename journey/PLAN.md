# A paid route is not a free look

This is a **separate** experiment, not another attempt at the two-choice
target. It does not change the released controller or its score. We
already know the old agent struggles when its choice first leads through
a common corridor. This test asks about *paid* improvements after a trip:
does remembering which location a choice can reach help on fresh routes?
Do not substitute a win on the other control tasks.

## Before seeing confirmation results

- Commit this plan, controller and scoring code first. One candidate:
  **RouteAgent**, corresponding to the development variant **once**.
  All other practice variants are retired, not alternatives if it fails.
  The two-stage ledger estimates which destinations a choice controls,
  then shares the *price* of a place across entrances, not the local
  action label. Entry and departure are rival alignments. If a direct
  charge might actually be the arrival payment, discount the overlap.
  Count immediate returns to the same reading, not just moves elsewhere.
- Selection used the public practice schedules, including twelve new
  rows per population after an initial six. In rehearsal, a destination
  clock alone lost motion on self-loops. The selected version fixed that
  while retaining a much higher rate of taking the improved route than
  the whole-trip notebook. Remaining concerns: lost fees, coincidental
  landmarks, a queue mistaken for a payoff and blind unmarked tasks.
  No practice tape, exposures from the earlier paid test or old transfer
  seeds enter the estimates. The new scrambled family was not screened.
- In addition to the study source, the only policy dependency is
  `graph_agent/revisit.py` from the frozen 5654bc7 product. No new
  training or counterfactual calls are permitted during a life. All
  candidate and rival choices take one real turn. The actor gets only
  binary readings, the actual bounded reward, the dimensions, reward
  index and a reset seed. Neither its current position in the board,
  a trip boundary, a listing of neighbors nor the horizon is given.

## Design

Each independently seeded bundle contains six pairs: passage, arrival,
visit, ferry, toll and scramble. They vary payment timing, movement
through uninformative states, queue length, whether a second origin has
to learn a different local action to reach the same destination, and
whether choosing to inspect means losing a local premium too. In
scramble, both sides of the destination use the same pool of unrelated
readings; whether the bill comes on entry or departure is also hidden.
On passage an oracle with a lucky fixed lag could be hard to beat.

A stable twin and a shifting twin agree up to the first *observed*
difference. One option that used to pay 0.10..0.34 now pays
0.91..0.985. The incumbent stays at 0.56..0.70. Other options, if
present, are at least 0.14 below the incumbent. In toll its pricey
entrance confers another 0.10..0.18 on the incumbent in lieu of sampling
something else. Every intermediary decision counts, including time
waiting around. Trips already in flight keep their departure's terms.
A journey unfinished at horizon pays only the steps actually experienced.
Opportunity measures use starts; delay uses the first eligible *settled*
probe and is capped at the available time. Outcomes are sampled as the
mean of one to three coins once per step, not multiple decisions.

There are 48 new bundles in each of three independent populations:
`switch` (2 commands, 352 steps, one coin), `junction` (3, 488, three
coins), `depot` (4, 640, two coins). Only junction shares common uniforms
across options. Others couple rewards by step and command, not by visit.
All share the same schedule of potential outcomes across controllers.
Each scene, bundle and population has equal weight. These are new
draws, not claims of testing unknown real-world physics. Only count the
six designated excursions as primary. Rotor/gravel test immediate
motion; still/decoy/blind test the absence of travel, irrelevant motion,
and payment without a distinctive terminal. Keep their numbers separate.
A matched free-price intervention repeats toll with only its surcharge
removed. Do **not** count that reuse as another independent scene.

## Fixed comparisons and acceptance

Compare to the delivered parent, an immediate map using shared entry
values, a discounted local notebook, two first-return books (mean,
standardized excess), first/second/third/fourth/last returned bill books
and a prequential mixture of those lags without movement information.
The lag books also check stale options; all rivals learn only on actions
they pay for. For transparency report the after-the-fact score obtained
by picking a *different* best rival for each scene. It is not a fixed
rival usable before observing a scene label.

- Primary: mean realized reward per 100 choices across both twins. Beat
  **every** fixed rival on that mean separately in every population and
  with a pooled paired lower bound (mean minus 3 standard errors) above
  zero. Require a positive mean margin on expected pay given the *paid*
  actions and on actual reward after the change. In stable twins both
  the full and the post-cut lower margins must exceed -1 point/100.
  This is a practical tolerance, not chosen by the user.
- Separate attribution checks: require positive lower margins (mean
  minus 2 standard errors) on primary return versus removing shared
  long-hop links and versus disabling explicit age and temporal fading.
  Show premium-only and direct-charge-only removals too. Decisive
  price test: before the hidden cut, compare how often the option that
  may improve is picked at cheap versus dear starts. Subtract the very
  same difference on the no-surcharge schedules. Require that paired
  effect's two-error lower bound to exceed zero, not just a favorable
  sign in a single run.
- A concrete witness must have previously sampled the incumbent and
  target, observed a lower mean terminal reward for the target, chosen
  the incumbent on at least 2/3 of its last 12 departures before the
  cut, settled an eligible check in the first third of remaining time,
  kept the old destination on a majority of post-cut starts in the stable
  twin and preferred the new destination on a majority in the changed
  twin. Report this conjunction as a share of **all** pairs; no
  conditioning on successes. Require a positive two-error lower gap to
  the parent and the strongest fixed rival by primary reward.
- Only `full_extension` means all gates above pass. Do not change gates
  if they fail. Per-scenario wins and losses and small mechanism effects
  remain visible. Intervals use the sample variance of **paired bundle
  differences** separately within each population and propagate those
  errors through the equal-weight mean. These are descriptive, not exact
  coverage guarantees or simultaneous confidence intervals.

Receipts contain the complete choices and actual rewards for both twins,
not hypothetical rewards for unchosen moves. Verification reconstructs
the corresponding states and bills independently of any summary, checks
matched histories and computes every comparison again. A separate
policy replay checks the choices themselves using the frozen source.
