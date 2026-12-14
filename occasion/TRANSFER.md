# Keeping a map when a sign matters

**Partial: 12/13. Do not promote either integrated controller.**
The new agent earned +0.430/100 vs Linked over complete lives. After an
improvement, its advantage was −0.079 [−0.210, +0.053] instead of the
required positive mean. The interval overlaps zero. That does not show a
large decrease; it does not establish the promised win either. Crossing
still has the highest raw mean on this draw and still has its separate
failure below. No substitution based on these results.

A good destination can remain valuable no matter how you got there.
**Crossing**, below, dropped too much shared information when it found
that action changed a visit. Its higher average masked slower adaptation
after a change. **Supported** starts from the older shared route estimate
instead. An earlier reading earns an override only if it explains a
payment better than both the pooled command and a rival allowed the
reading but no command. This is predictive evidence, not proof of
causation. The command still has to be paid for.

[Registered before opening the new sample](HOLDOUT.md): candidate
9d447b3, evaluation 50800a4. Same [12 decisions](RELAY.md), plus a
thirteenth against the previous failure. Independent new seeds (indices
20–39 in each of three strata), same task families. The unit of
comparison is one entire 22-task bundle, not one observation. Each of
the six methods paid for **1,095,536** commands, 6,573,216 in total. Every
overall score weights the three panels equally, not every tick equally.
The notebook relay alone gets to choose a strategy by panel in advance.
All other methods use one policy across tasks; instances reset between
lives, not at a hidden change. Compare columns here, not scores between
different samples.

| Method | Combined | Original | Direct | Journey | Street | Lamp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Crossing | 57.105 | 61.145 | 68.006 | 55.379 | 53.430 | 51.233 |
| Supported | 57.072 | 60.903 | 67.713 | 56.004 | 53.935 | 51.095 |
| Linked | 56.641 | 61.051 | 67.987 | 56.138 | 53.786 | 49.570 |
| Notebook relay | 56.261 | 60.157 | 68.304 | 54.595 | 51.864 | 50.372 |
| Revisit | 56.124 | 61.167 | 68.095 | 53.783 | 51.906 | 49.277 |
| Occasion | 54.829 | 57.618 | 59.152 | 54.462 | 53.402 | 51.196 |

| Supported minus… | Paid / 100 [±2 SE] | Reed, clay, dune | Stable | Stable tail | Changed tail | Expected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Crossing | -0.034 [-0.112, +0.044] | -0.049, +0.024, -0.076 | -0.077 | -0.130 | +0.030 | -0.066 |
| Linked | +0.430 [+0.366, +0.495] | +0.321, +0.495, +0.474 | +0.654 | +0.847 | -0.079 | +0.420 |
| Notebook relay | +0.811 [+0.707, +0.914] | +0.243, +0.960, +1.228 | +0.666 | +0.770 | +1.374 | +0.788 |
| Revisit | +0.948 [+0.872, +1.024] | +0.642, +1.071, +1.130 | +0.945 | +1.155 | +1.124 | +0.939 |
| Occasion | +2.243 [+2.111, +2.375] | +2.046, +2.450, +2.233 | +1.742 | +1.449 | +3.480 | +2.237 |

| Service / rival | Paid | Lower (3 SE) | Stable | Stable tail | Changed tail | Expected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original / Revisit | -0.263 | -0.423 | -0.331 | -0.477 | -0.264 | -0.244 |
| cash / Linked | -0.273 | -0.424 | -0.157 | -0.230 | -0.701 | -0.288 |
| travel / Linked | -0.135 | -0.386 | +0.105 | +0.143 | -0.672 | -0.193 |
| interleaved / Linked | +0.149 | -0.210 | +0.247 | +0.171 | -0.215 | +0.059 |
| lamp / Occasion | -0.101 | -0.189 | -0.092 | +0.001 | -0.037 | -0.112 |

| Lamp | Intended effect (pp) | Other effect (pp) | Other skill kept (%) | First test delay | Whole chain / 240 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crossing | +47.87 | +0.43 | 92.83 | 13.05 | 92 |
| Supported | +49.03 | +2.65 | 91.03 | 11.53 | 121 |
| Linked | +36.77 | +37.20 | 70.45 | 2.22 | 11 |
| Notebook relay | +27.89 | +15.89 | 75.80 | 6.48 | 28 |
| Revisit | +10.20 | +4.36 | 50.57 | 6.70 | 12 |
| Occasion | +50.08 | +2.33 | 91.57 | 11.95 | 106 |

The brackets show ±2 standard errors of paired bundle differences,
not exact confidence guarantees. Means and bounds use unrounded values.
For preservation the lower three-error bound on paid earnings and each
of the four auxiliary means must exceed −1. All five groups cleared
that safeguard. Only 9/22 individual task means beat Linked; **16/22**
beat the notebook relay. This is not uniform superiority.

### What the repair did and did not fix

- Compared on the *same* fresh draws against Crossing, improved tails
  went up 1.404 per 100 ticks on journeys and 0.707 on the street, but
  down 0.848 for direct service and 0.300 in the original nine-family
  panel. Net difference in improved tails: just +0.030
  [−0.099, +0.159]. That clears a guard, not a superiority claim.
- Change the road only: use of its monitored command rises +49.64
  percentage points and the shop command changes −0.54. Change only the
  shop: +42.75 there, −1.31 on the road. A new option can be used
  selectively without having to forget everything else.
- A full chain means seeing a worse alternative, learning the old
  preference, sampling early, switching when appropriate and preserving
  the two other commitments. See [PLAN.md](PLAN.md). Supported still
  fails at least one link in 119/240 pairs. Delay counts eligible
  opportunities skipped, censored at the available number if never tested.

### Why the last gate failed

Post-hoc accounting of the **same** 60 held-out bundles. No training,
no new population, no change to the verdict. Numbers below are Supported
minus Linked per 100 ticks of the *improved suffix*, with the original
weights. A small gap across unrelated tasks hides two opposite effects.

| Draw | Original | Direct | Journey | Street | Lamp | Combined |
|---|---:|---:|---:|---:|---:|---:|
| Reed | −0.154 | −1.397 | −1.580 | −0.558 | −0.785 | −0.706 |
| Clay | +0.043 | −0.550 | −0.362 | −0.080 | +1.039 | +0.250 |
| Dune | −0.371 | −0.158 | −0.074 | −0.006 | +1.107 | +0.219 |

The shorter population is not just shorter: it also has two commands,
different payoff noise and other changes. **Do not infer a duration
effect.** One concrete difference can be checked within the two larger
populations too. In the lamp panel, did the improvement make one command
best regardless of the earlier lamp, or must the two still be treated
differently?

| After improvement | Pairs | Paid difference [±2 SE] | Delay Supported / Linked | Improved command taken, % |
|---|---:|---:|---:|---:|
| Same command now best for both | 160 | −0.507 [−0.609, −0.405] | 8.99 / 1.28 | 55.79 / 88.87 |
| Different commands still needed | 80 | +2.375 [+2.209, +2.542] | 16.60 / 4.09 | 51.59 / 44.18 |

Clay: −0.244 vs +2.322. Dune: −0.213 vs +2.428. All 80 Reed pairs are
the shared case. The 160/80 split is across pairs in 40/20 bundles;
the four lamp tasks in a bundle are not counted as independent data.
The improved-command rate is on the affected lamp after the cut.

The saved cash flows in `why.json` reconcile each difference with the
actual paid command. On the affected sign, take its expected payoff at
the old rate plus any increase that command now earns. Add expected pay
under the other sign, then the realized residual. Waiting and travel have
identical payments, so cancel. This is an identity on the chosen paths,
**not** a claim that rerunning the learner in an unchanged world would
have produced the same choices.

| Case | Old rate | Extra income captured | Other sign | Draw noise |
|---|---:|---:|---:|---:|
| Same command | +1.031 | −1.642 | +0.120 | −0.016 |
| Distinct commands | +0.546 | +0.319 | +1.530 | −0.020 |

The smaller apparent delay of Linked is not by itself evidence of
timely reasoning. On the shared cases an agent repeating one command
is capable of reaching the full expected payoff after the cut. In the
distinct cases even the best **fixed** command in hindsight for that
suffix trails the sign-aware maximum by 2.859/100 on average. Neither
of those hindsight comparators is a competing learner.

### Would the same learner actually choose differently?

At the last encounter in each improved life, replay the paid prefix,
make a copy before the sign, show one sign to each copy and stop at the
same fork **before** its payoff. Both copies see the same intervening
observations and payments; actions can differ. Check the factual history
against the receipt. This is a post-hoc diagnostic, not a training step,
an additional world, or a way of changing any score. See
`intervention.json` and `account.py --intervene`.

| Correct rule at the end | Supported: both right | Linked: both right | Supported: same choice | Linked: same choice |
|---|---:|---:|---:|---:|
| One command for both signs | 146/160 | 146/160 | 147/160 | 157/160 |
| Two distinct commands | **64/80** | 3/80 | 8/80 | 76/80 |

The 64 include 32/40 in **each** three-action population. The old
policy usually makes the same choice even where that is wrong. Yet
when one command does suffice, the new agent often gets there by the
end too. This directs attention to the price of late discovery and
adaptation, not just the final ability to repeat a good move. One
successful final response does not imply a paid chain or a general
capacity outside these finite worlds.

### Where to spend one more experiment

The next falsifiable question is when the agent should share
**evidence for a check** without sharing the **decision** itself.
Does a recent high payment for a neglected command elsewhere warrant
an earlier *paid* local test? An opposite condition must be included:
the command remains unhelpful here, so an extra check costs money.
The effect should reverse on the first informative local payment,
not after a fixed number of turns. Keep short, long, shared and
distinct cases separately visible, randomize which setting lasts
longer, compare to a notebook with the same privilege, then stop on
non-improvement. This is a proposal, not a feature or result.

<details>
<summary>All 22 individual tasks (earned per 100 paid moves)</summary>

| Task | Supported | Crossing | Linked | Revisit | Occasion | Notebook relay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| approach | 51.14 | 51.20 | 49.63 | 48.93 | 51.16 | 50.46 |
| bit | 59.49 | 59.84 | 59.84 | 59.74 | 56.62 | 58.90 |
| both | 54.89 | 54.43 | 54.80 | 53.09 | 54.23 | 53.11 |
| destination | 51.17 | 51.33 | 49.54 | 48.84 | 51.28 | 50.37 |
| early | 51.16 | 51.35 | 49.73 | 50.79 | 51.26 | 50.58 |
| echo | 53.02 | 53.24 | 53.07 | 53.22 | 52.39 | 52.56 |
| ferry | 50.90 | 50.17 | 51.07 | 49.12 | 50.62 | 48.87 |
| flicker | 65.43 | 65.57 | 65.62 | 65.57 | 59.45 | 63.57 |
| local | 63.48 | 63.75 | 63.84 | 63.88 | 58.56 | 62.26 |
| lure | 50.91 | 51.05 | 49.38 | 48.55 | 51.08 | 50.09 |
| market | 58.32 | 58.48 | 57.75 | 58.54 | 57.20 | 58.79 |
| noise | 66.14 | 66.50 | 66.50 | 66.62 | 56.70 | 66.93 |
| pair | 58.48 | 58.90 | 58.85 | 58.89 | 56.01 | 57.28 |
| plain | 64.74 | 64.74 | 64.74 | 64.74 | 64.81 | 64.48 |
| price | 71.97 | 72.10 | 72.09 | 72.11 | 62.75 | 72.28 |
| return | 57.88 | 58.04 | 58.06 | 58.12 | 53.28 | 57.93 |
| road | 53.08 | 52.32 | 52.91 | 50.89 | 52.61 | 50.97 |
| rotor | 65.20 | 64.12 | 65.51 | 63.06 | 60.89 | 65.43 |
| scramble | 51.92 | 51.86 | 51.84 | 49.17 | 51.88 | 49.48 |
| shop | 53.83 | 53.54 | 53.65 | 51.74 | 53.36 | 51.51 |
| sign | 65.03 | 65.41 | 65.37 | 65.56 | 58.01 | 65.70 |
| tariff | 67.30 | 67.75 | 67.69 | 67.78 | 60.24 | 65.63 |

</details>

---

## Earlier attempt: a higher whole-life score still missed the transfer target

**Partial, 9 of 12 conditions. Do not replace the previous controller.**
This test describes CrossingAgent (15e7958), not the standalone lamp
study and not the earlier recheck qualification. [Rules](RELAY.md)
were frozen at acae9dd. Twenty independent bundles in each of three
populations. Each bundle contains 22 task labels, each with one or more
paid lives. Each of the five entrants paid for 1,096,538 commands:
5,482,690 in all. The common steady street is not counted three times.

| Entrant | Combined / 100 | Original nine | Direct | Journeys | Street | Lamp |
|---|---:|---:|---:|---:|---:|---:|
| Crossing | **57.195** | 61.284 | 67.939 | 55.411 | 54.057 | 51.165 |
| Linked | 56.703 | 61.171 | 67.837 | 55.998 | 54.251 | 49.574 |
| Relay of notebooks | 56.319 | 60.366 | 68.171 | 54.378 | 52.069 | 50.383 |
| Revisit | 56.208 | 61.322 | 68.015 | 53.889 | 52.059 | 49.316 |
| Occasion | 54.956 | 58.009 | 58.937 | 54.691 | 53.453 | 51.166 |

Equal thirds to original, mixed services (direct, journeys and street
equally weighted within this third), and lamp. Same price of a test.
The notebook relay alone could select a different strategy by panel.
Do not compare this scale to a single panel from another study.

| Crossing minus... | Paid / 100 [±2 SE] | Three stratum differences | Stable | Stable tail | Changed tail |
|---|---:|---:|---:|---:|---:|
| Linked | +0.492 [0.426, 0.559] | +0.474, +0.474, +0.528 | +0.770 | +1.079 | **−0.038** |
| Relay | +0.876 [0.765, 0.988] | +0.495, +0.866, +1.269 | +0.786 | +1.041 | +1.431 |
| Revisit | +0.986 [0.900, 1.073] | +0.754, +1.010, +1.195 | +1.023 | +1.360 | +1.206 |
| Occasion | +2.239 [2.098, 2.380] | +2.172, +2.122, +2.422 | +1.795 | +1.642 | +3.443 |

### Why three conditions failed

1. Changed tails overall vs Linked: **−0.038**. Not evidence of a
   meaningful loss by itself, but not the required positive mean either.
2. On journeys vs Linked: −0.587 overall, with lower three-error bound
   −1.048, below −1. Changed tails cost **1.650** per 100, not within
   the one-point tolerance. Stable tails actually gain 0.170.
3. On the street vs Linked: −0.194 overall. Stable tails gain 0.163;
   changed tails lose **1.136**. The responses remain selective: changing
   the road alone increases its new option +29.5 points, the counter
   +0.72. Changing only the counter gives +42.57 there and −2.01 on the
   road. Acting on the correct service is not the same as acting promptly.

### What survived

Crossing loses only 0.038/100 vs Revisit on the original panel and 0.001
vs Occasion on lamps. For the same monitored action its use rises +49.23
points under the affected lamp vs +0.52 under the other. Correct use on
the other lamp is 93.07%. But the full chain remains just 83/240 vs
131/240 for Occasion, 29/240 for the relay and 7/240 for Linked.
A first test under the changed lamp takes 14.11 eligible chances vs 11.22
for Occasion and 7.68 for the relay, counting untested lives at their
remaining length. Thus this is a retention win, not a clean speed win.

The transfer target was deliberately stricter than the original user
milestone. Missing this one does not change the earlier paired recheck
result. It does rule out selling this as one uniformly better replacement.

### Test for a misleading shortcut

In 160/240 lamp worlds the newly good command is already good under
the *other* lamp. Repeating it regardless of the old signal could then
look like successful memory. In the remaining 80 worlds it is a third
command that was originally poor under both signals. Keep these worlds
visible and intervene on the remembered signal, not just on payments.

At each of three points, copy the actor before the lamp, feed each
possible lamp separately with the same surrounding readings and pay,
and stop before the fork pays (see `contrast.py` and `contrast.json`).
Test both choices at the last encounter before the hidden change, the
last unchanged encounter, and the last improved encounter. Each clone
starts from that policy's paid history. No clone affects the actual score.

| Method | All 3 dual choices / 240 | Plus full paid chain / 240 | Third command: all 3 / 80 | Plus full chain / 80 |
|---|---:|---:|---:|---:|
| Crossing | 160 | 63 | 44 | 21 |
| Occasion | 141 | 92 | 34 | 13 |
| Relay | 27 | 9 | 4 | 0 |
| Linked | 1 | 0 | 1 | 0 |
| Revisit | 11 | 3 | 4 | 0 |

Crossing often *can* use the signal yet did not test the new option
promptly. On the harder subset its joint result beats Occasion; on
the full set it trails. These are secondary diagnostics of this same
cohort, not extra fresh data or replacement decision rules.
