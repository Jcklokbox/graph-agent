# What if checking the old option costs a trip?

**On the paid routes, yes. As a stand-alone replacement, no.**
The agent learns that a choice here makes a place more likely to appear
later. It can remember the *value* of that destination from another
entrance without assuming that the same local command will reach it.
There is no supplied map, landmark, known move duration or notification
that a price changed.

## Start here

Inside the portable folder, with Python 3.11 and the standard library:

```sh
python3 -B -S -m journey.demo
python3 -B -S -m unittest journey.test_route
python3 -B -S -m journey.study sample receipts
python3 -B -S -m journey.cash receipts
python3 -B -S -m journey.exposed old.json.gz
```

The first command takes two versions of the same road. An old route
still pays 0.65; the previously inferior option used to pay only 0.15 and
may now pay 0.95. The first test after the switch occurs on trip 78.
Before collecting the new bill the option scores 0.448 versus 0.633.
Its explicit age premium reverses the decision: 0.652 versus 0.650.
On the last twelve trips it is used **zero** times if still bad and
**twelve** if better. The simple excess notebook checks earlier and
just beats us in the changed world. A demo alone proves little.

`sample` reconstructs all payments in the registered study and
independently reruns the first bundle of every population for every
policy. Replace with `verify` for receipts only, `repeat` to recreate
every decision as well, or `make new-folder` for a clean separate run.
Existing compatible blocks in `make` are checked and reused; leave the
supplied receipts alone. Use `--jobs 1` on a small machine. The old
transfer comparison also accepts `--repeat` to repeat the new actions.
The frozen plans are in [PLAN.md](PLAN.md), not inferred from the scores.
The compact distribution contains exactly the parent policy module and
the earlier World class needed here, not the rest of the application.
In a full source checkout install the repository dependencies and run
with `PYTHONPATH=development` instead of `-S`.

## What changed

One online choice uses `step(x)`, followed by `learn(y)` with its actual
arrival and payoff. The next `step` begins at that arrival. Each binary
reading other than the supplied reward index is anonymous. In
[controller.py](controller.py), `RouteAgent.last_decision.explain()`
prints the comparison *before* feedback.

1. On seeing a reading again, recover the paid path since its previous
   occurrence, if within the last 32 observations. Record the first
   appearance of other readings along it; do not count a long wait as
   multiple visits. An immediate self-transition is a real outcome.
2. Compare a common arrival frequency to separate frequencies per
   departure action. Select strongly supported destinations by positive
   excess incidence. Separately track whether a reward travels better
   with the entering or the departing reading. When an entry and an
   immediate response may refer to the same payment, shrink the latter
   by their estimated overlap.
3. Combine the local difference, remembered destination value, and an
   age premium. When motion is not established, score competing receipt
   alignments by how well they predict each *next* paid result. A
   one-step arrival map covers immediate motion. These are approximations,
   not a solver with a known horizon, exact probabilities, or an optimal
   check schedule. The score is a ranking, not a promised reward.

## Locked result

Freeze **3f903b8**. Each policy paid 852,480 primary actions across 864
matched pairs in 144 independently seeded bundles. Every transit step
counts. The other scenes and repeated zero-surcharge panel are separate.
16 policies including removals took 27,279,360 steps in total. A
single-generation run took 396 seconds on four workers. No main branch,
application default or historical submission changed.

| Policy | Reward/100 | Stable | After improvement | New use % | Full chain % |
|---|---:|---:|---:|---:|---:|
| Route | **52.100** | 50.51 | 56.94 | 71.60 | **40.625** |
| Best fixed notebook: excess | 51.599 | 50.38 | 55.34 | 47.20 | 21.18 |
| Parent 5654bc7 | 49.651 | 48.30 | 53.46 | 37.10 | 2.66 |
| Remove long-hop links | 51.89 | 50.64 | 55.92 | 54.47 | 31.83 |
| Remove clock and fading | 51.65 | 51.27 | 53.22 | 11.85 | 0.46 |
| Remove explicit age premium only | 52.05 | 51.11 | 55.21 | 42.14 | 14.35 |
| Omit immediate fee in link score | 52.19 | 50.56 | 57.18 | 74.46 | 47.22 |

The full chain counts **all** pairs, not only successful starts. The
agent must have sampled both, observed the target as inferior, favored
the incumbent, checked in the first third of the remaining time, kept
the incumbent in the stable twin and actually switched in the changed
twin. That is 351 of 864 for Route versus 183 for excess and 23 for
the parent. The faster first probe of the parent (32.7 versus 45.2
steps) does not imply better behavior: it often lacked the old habit.

- Paired mean gains are **+0.501** over excess (two-error interval
  +0.378 to +0.624), **+2.449** over the parent (+2.314 to +2.584).
  Against excess by population: +0.595, +0.708, +0.200. Stable reward
  changes by +0.122; after the hidden boundary in stable worlds by
  +0.144. The independent trip account in [cash.py](cash.py) closes
  the +0.501 gap as +0.010 before, +0.053 on stable tails, +0.432 on
  improved tails and +0.006 sampling residual, all on the same
  full-horizon denominator.
- Knowing routes, prices and change times but not future coin tosses
  would give 54.326 expected reward/100. We get 52.024, versus 51.529
  for excess. That closes 17.7% of *this notebook's remaining gap on
  these roads*, not a percentage of intelligence or project completion.
- Before any change, the future challenger is chosen on 27.12% of
  cheap and 22.51% of dear starts. Removing the difference on the
  no-surcharge twins leaves **+4.02 points** (+0.81 to +7.23). This
  is sensitivity to a cost, not proof of optimal timing. Merely removing
  the explicit fee term actually gives +0.086 reward/100 on average
  (two-error interval -0.008 to +0.180). The particular way of modeling
  price is *not* shown necessary.
- Long-hop links add +0.213 (+0.123 to +0.303), but lose 0.075 in one
  population. The clock and fading together add +0.453 on the equal
  mixture, cost 0.762 in stable worlds and gain 1.669 in changing ones.
  If fewer than about 31% of comparable lives change, this tradeoff
  reverses at these point estimates. The premium alone is unresolved
  (+0.054, -0.074 to +0.183). Checking is not free.

## Counterexamples matter

At fixed delay, a notebook taking exactly the third bill scores 55.50
to Route's 54.18. Selecting the best rival separately after being told
each family gives 51.85 overall, not a feasible online comparator. On
decoy motion, Route scores 51.81 against 52.47 from a simpler immediate
map. The two road controls average 64.49 versus its 64.68. On the
three other controls Route averages 56.75 to excess 56.36.

On the *old, already known* transfer, the tunnel improves **47.66 →
53.38** and the ring **57.74 → 61.74** over the parent. A fixed last-
bill notebook still wins the tunnel at 55.30. On irrelevant flashing
sensors the standalone route loses **63.08 → 53.24**, and across that
whole old panel **58.49 → 56.28**. This is why we keep the specialist
separate. Its capacity is bounded by the observable state alphabet and
the 32-step return window. Correlation between a choice and a distant
state is evidence, not an intervention on every alternative.
