# Who pays, and which other rule can be borrowed?

[Current record](README.md)

## P23 · independent transfer challenge

20:02 UTC. [P21–22](combine.md) raw tapes: owner Library
`graph-agent-transfer-evidence-09.zip`, 1923876 bytes, SHA-256
`8e14e55a702321bb244c18793f38eeae538ad89c3317a25a485202004645aa92`.

The designer received the interface and capability question but
**not** the proposed algorithm, earlier results or hypotheses about
its failure. Delivered [plan](reservation.md) and [case](challenge.py)
by 20:01:33 UTC. Same model family, shared machine, instructed separation,
no access isolation. Open test. SHA-256 of the unmodified plan
`bad49fe1630c672aefc5ef0f8c294c0fec2f1edf9a2a7aaf3689f07730048ad2`,
generator and reference
`ee071060e82687928b2fcad46ad313a731be129ea7d48170540bdc7422852c02`.
Only the test import changes to fit the package. Design turn under
5 min 20 s, not blocking the concurrent P22.

**Weave as frozen at P21** vs the supplied TD notebook; no new
adaptation. Compatibility checks with CurrentMarker, Context,
MutualFresh, MixedRace and ArmAge are descriptive. The designer's
three-stage criteria and superiority rule stand. [Readout](reservation.py)
uses 16 calls to Random.choice with replacement per region per draw,
same random stream as specified. First conflicting and aligned
observations use different calendars, not a counterfactual switch in
one saved state. A decision right at the fork **and** actual collection
are both necessary. Loading a correct reservation is worth −.15
relative to waiting at the fork; only collection makes it useful.
Weave estimates near-term prices on the recurring address; the
deferred payment arrives on a **different** one. I expect an isolated
collection failure before transfer. Distinguish failing preparation,
early combination and later adaptation. The next action depends on
that distinction, not on the grand mean. Do not select a new primary
after seeing these calendars. `transfer.study cold checked`, cap
1,200 s; mandatory repetition and all-bill check.

### P23 · independent result · 20:06 UTC

**Reject**. Preparation, first combination and cold behavior **all fail**
for both Weave and the supplied notebook. No superiority claim. The
stages, in order: direct same/opposed and deferred aligned in training
tail (%); first collection same/opposed (each /8); first 16 deferred
collection same/opposed (%) and net gain in cents per such round.

| Actor | Layout | Training | First | Cold | Gain |
|---|---|---:|---:|---:|---:|
| Weave | Brook | 95.3/95.7/9.0 | 2/0 | 9.4/8.6 | −0.45 |
| Weave | March | 99.2/99.6/9.4 | 0/2 | 10.9/8.6 | −0.12 |
| Notebook | Brook | 78.9/88.7/22.1 | 1/2 | 24.2/14.1 | +3.96 |
| Notebook | March | 80.1/82.8/27.5 | 4/1 | 25.8/4.7 | +1.15 |

Totals 2/16 in each stratum vs 5/16 and 3/16. Paired cold gain
−4.41 and −1.27 cents, mean **−2.84 [−4.94,−0.91]** vs that
notebook. Neither an isolated transfer failure nor evidence of a
superior reference by the registered criterion. Late deferred
collection still 7.8/8.6 vs 21.9/18.0%. Reprice and summarize via
`python -B -S -m transfer.reservation PATH` on the saved tapes.

Post hoc split: 828 waits, 102 wrong, **94 right and all 94 claimed**
on 1,024 training-tail options. The prerequisite missing in Weave
is the purchase, not the collection move. The action that enables
the next one hurts on its own. Context's different error: 993/1,024
collected, but **followed the display 16/16 times** at the first
deferred conflict. Its training direct conflict accuracy in Brook
was 48.4%. None of seven methods pass. 224 lives, 483,840 paid
turns, 14 repeated, 24.50 s wall, 127.01 s CPU. Do not use this set
as fresh evidence again.

### P24 · which payment belongs to the purchase?

Pay for the *next physical command* as well as this one. No mode,
address identity, cut, phase or fixed terminal bonus; unchanged
recency and actual order. [TwoBills](twobills.py) averages consecutive
payments, not consecutive visits. A last unpaired charge earns no
credit. Forecast as in Weave; also try omitting that forecast
(TwoImmediate) to test its necessity. The bill after a direct choice
is constant here. This cannot tell whether summing it on arbitrary
unrelated tasks would be safe.

Prediction for TwoBills: in **each** layout all three preparation
rates at least 70%; still fail the registered combination and cold
criteria because no address transfers its order cue to a display
it has never seen contradicted in deferred mode. Reject this
explanation if either part flips. Check counts bought vs collected,
cold price, both old methods' tapes and all other original criteria;
no superiority claim from reuse. No sweep. `transfer.study bills
checked`, cap 600 s. If prepared but unable to combine, ask whether
an address can borrow a **relation**, rather than past prices,
and expose the loss on an observationally identical prefix where
the other rule wins.

### P24 · the preparation prediction failed · 20:09 UTC

TwoBills paid for the prerequisite: 878 collected, 46 more bought
correctly but missed, 47 wrong, 53 waited. Brook/March 85.2/86.3%
tail collection. Yet **direct** same/opposed collapsed to 30.9/31.3%
and 27.7/34.4%. First 16/16 aligned vs **0/16** conflict; 15 followed
the display, one waited. Cold collection 65.6/3.1 and 57.0/3.9%,
net +2.29 and +0.20 cents. Late 32.0 and 37.5%. Against the supplied
notebook −1.32 [−3.70,+1.04] cents cold. No stage passed. Omitting
the next visit forecast collected 881 on the training tail but still
≤36% on every direct slice. Same 64 overlapping paid histories
(138,240 steps). 128 lives + eight repeats, wall 4.58 s, CPU 25.03 s.
A constant extra bill cannot change the ranking of a direct pair,
but halving payment differences also weakens a prequential contrast.
This is **a candidate** explanation, not a mechanism proof.

### P25 · transfer a temporal question or a conditional command?

[One small ledger](induct.py) at each raw address. Compare orders
using **actual immediate bills**; compare action prices over the
last 128 consecutive payment pairs for that address. No Weave
forecast or previous-action condition here. DirectOrder never asks
a different address. Induct borrows the strongest supported
two-sided ranking if the prevalent sign here already agrees with
that donor and all actions have local support on that side. Only a
rare sign can borrow and only until the proposed action is bought
under it. ReuseQuestion sees the same donor question but not which
new action to try. Dictate applies any strongest proposal regardless
of local support; it can overwrite the payoff-collecting move itself.

**Exposed fixture**. Predict Induct passes all three behavioral stages
in the independent protocol and beats DirectOrder and ReuseQuestion by
at least four first conflict completions each. Any miss blocks that
interpretation; check actual directed choices, not merely counts.
No superiority claim (the supplied notebook failed preparation).
Even a pass would be a convention about extrapolation, exposed to
a counterworld that rewards the current display only for reservations.
New maps and an opposite world are necessary before advancing.
`transfer.study import checked`, cap 600 s.

### P25 · succeeded on the exposed fixture · 20:12 UTC

[Fixed-tape diagnostic](adoption.py), `dilution` on bills. For each
of 64 direct address histories at the end of training, keep observations
and actions fixed. Compare prequential **immediate** vs **averaged**
price reads. Extra .50 is constant. Accepted orders 63 → **0** on
Weave tapes (mean lead over fee +5.34 → −2.01 nats); 64 → **5**
on TwoBills tapes (+8.63 → −1.19). This is a direct effect on the
order selection rule; not a counterfactual measure of how much income
it caused on an adaptive policy.

Induct training same/opposed/deferred 90.6/90.6/95.5% Brook,
88.3/87.1/95.1% March. First 8/8 and 8/8, then 7/8 and 6/8
respectively. Cold 97.7/95.3%, +33.38 cents and 94.5/87.5%, +30.70;
late 100/96.9%. Paired cold advantage vs supplied notebook
+29.48 cents [26.40,32.17], but it fails preparation so this is
**not** superiority by the original rule. 15/16 aligned, **14/16**
conflicts. All 14 successes used the borrowed instruction, the other
two followed the display. ReuseQuestion received a proposal 14 times
and won **4/16**; same three training scores. DirectOrder won **0/16**.
Use `transfer.adoption direction` on the import folder for replay.
The distinction matters for the first response, not eventual aptitude:
ReuseQuestion reached the same late collection and its full-life gains
were within 0.05 per 100 of Induct in either region.

**Cheaper rival:** Dictate passed too, 16/16 and 14/16 first, 33.83
and 31.43 cents cold. Blindly following a donor can solve purchase
**and** collection where both want the same earlier action. No
advantage to the support check demonstrated. 224 lives + 14 repeats,
8.99 s wall, 51.95 s CPU. Identical 96 common tapes, 207,360 steps.

### P26 · ambiguity, not a free skill

**New open calendars.** [Swap](swap.py) changes every complete word
by a uniformly shuffled bijection, permutes command roles, moves the
payment index and replaces fixed travel by 1–4 steps of flicker (Drift)
or persistent display (Buzz). No map, bit position or task ID is
supplied. 16 calendars each. Same intervention economics and balanced
packs as P23; 328–400 warm-up rounds and 192 more. The direct price
still obeys the earlier announcement. Deferred prices **either** follow
the announcement (Recall) **or** always follow the display (Display).
These rules are indistinguishable before the first deferred disagreement.
Check actual choices through the last identical *input*, including
equal payments but a potentially different reservation receipt.

Freeze P25 Induct vs Dictate, ReuseQuestion, DirectOrder, the supplied
notebook and Context; no new variant. Primary: in both layouts
independently, Induct ≥70% on each of the three trained prerequisites,
≥12/16 collections on the **first actual conflict** and both collection
rates ≥70% with ≥15 cents net in the first 16 deferred rounds under
Recall. Stronger question than P25: first actual conflict for **all**
calendars rather than just the subset with a conflict on the first
deferred test. Report the unavoidable cost on Display. Recovery, not
clairvoyance: on Display require at least 70% conflict collection on
the last eight conflicts and at most 10 points below DirectOrder,
separately in each layout. The extra support checks are justified
here only if they lose ≤3 cents/round in cold gain on Recall vs
Dictate but save ≥10 on Display (both layouts). A pass on one side
does not discharge the other. No claim about closed or unrelated
worlds. `transfer.study swap checked`, cap 1,200 s. Next, inspect
how often this mechanism really matters in earlier multi-skill worlds;
do not select on one mean alone.

### P26 · answer · 20:16 UTC

P23–25 tapes in owner Library `graph-agent-transfer-evidence-10.zip`,
934588 bytes, SHA-256
`3768c46e6eb4f9f8ab2f366839bf63ffbf11c533a81af71438cbace8bcc8167b`.

**Recall behavior and Display recovery passed; the extra early-price
criterion did not.** Induct training same/opposed/deferred 92.2/90.2/
95.9% Drift and 98.0/95.7/97.9% Buzz. First actual conflict won 15/16
and 16/16 on Recall; 1/16 and 0/16 on Display. Cold same/opposed
99.2/96.9% and 96.9/100% Recall, 97.7/46.1% and 98.4/22.7% Display.
No separating information before this purchase: 192 pairs checked
for identical action through the last identical input, 393,423
paired steps. On 152 pairs a real purchase made the receipt differ
immediately after the first conflict. Waiting did not.

| Actor | Recall first /32 | Display first /32 | Cold cents, R/D | Final 8 conflicts %, R/D |
|---|---:|---:|---:|---:|
| Induct | 31 | 1 | 34.21 / 19.54 | 98.83 / 100 |
| Dictate | 31 | 1 | 34.59 / 7.93 | 100 / 0 |
| ReuseQuestion | 8 | 10 | 28.50 / 24.56 | 98.05 / 100 |
| DirectOrder | 0 | 30 | 7.45 / 33.54 | 3.52 / 98.05 |
| Notebook | 0 | 4 | 2.07 / 6.05 | 9.38 / 35.94 |
| Context | 0 | 32 | 8.56 / 33.32 | 1.95 / 97.66 |

Induct minus ReuseQuestion +5.7 [4.4,7.0] vs **−5.0 [−6.8,−3.3]**
cold. Whole-life means only 54.99/54.88 vs 54.97/54.94. This is a
choice of inductive bias, not a universal improvement. Both Display
layouts reached 100% final conflict collection for Induct, yet the
second conflict still succeeded only 1/32 and mean opportunities lost
before first collection were 3.25 and 6.94. Cold net vs Dictate −0.16/
−0.61 cents on Recall, +13.75/**+9.47** on Display; last below +10.
The contrast combines support checks and relinquishing control after
an actual purchase. Do not credit one of the two individually. A
simpler rival is one trial and then local discretion. 384 histories,
1,177,680 steps, 24 repeated, wall 68.38 s CPU 374.37 s. Induct
0.117 vs notebook 0.015 vs Context 1.315 CPU ms/step including
bookkeeping. Evidence: [swap](results/swap.json), [cost](results/swap-cost.json).
Next: test how much of this solves a different form of credit and
preparation. No promotion or new tests selected on the average alone.
