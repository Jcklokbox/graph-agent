"""Audit query information, opposed hidden rules, and the scoring measure."""

import unittest
from collections import Counter
from itertools import product
from unittest.mock import patch

import numpy as np
from eval.scripts.contrast_probe import (
    FRESH,
    ORIGINAL,
    SHUFFLES,
    WORLDS,
    broken_pairs,
    collect,
    controls,
    evaluate,
    held_out,
    initial,
    offers,
    pair_surprises,
    prepare,
    scramble,
    select,
)
from eval.scripts.inquiry_probe import alias_case
from eval.scripts.recall_probe import Sequence, read
from research.distinctions import Attempt, fit


class Contrasts(unittest.TestCase):
    def test_equal_initial_feedback_and_actual_trace_names(self):
        def alternatives(x, marker, scene, names):
            data = dict(zip(names, x, strict=True))

            def first(j, m):
                key = f"first(x{scene.order[j]}={m ^ scene.mask[j]}):x{scene.order[2]}"
                return data[key] ^ scene.mask[2] ^ scene.flip

            return first(marker, 1), first(1 - marker, 0)

        for i in (9021, 9022):
            scene = Sequence(i)
            tape, names = initial(scene)

            for e, (row, trial, a, err) in zip(tape, scene.training(), strict=True):
                self.assertEqual(e.origin, tuple(read(trial, "both").values()))
                left, right = alternatives(e.origin, row[6] ^ scene.route, scene, names)
                self.assertEqual(left, right)
                self.assertEqual(e.reward, int(a == left) ^ err)
            for pair, *_ in offers(scene):
                for z in pair:
                    self.assertEqual(z.answers, alternatives(z.x, z.marker, scene, names))

    def test_no_single_or_joint_recent_clock_history_predicts_either_reading(self):
        scene = Sequence(9023)
        probes = list(held_out(scene))
        history, _ = initial(scene)
        seen = {e.origin for e in history} | {z.x for pair, *_ in offers(scene) for z in pair}
        self.assertTrue(seen.isdisjoint(z.x for z in probes))
        self.assertEqual(len(probes), 2048)
        for source in (0, 1):
            # Current four sensors and all 56 clock bits.
            counts = Counter((z.x[:60], z.answers[source]) for z in probes)
            self.assertTrue(all(n == counts[x, 1 - b] for (x, b), n in counts.items()))
        for stable, source in WORLDS:
            self.assertEqual(sum(z.useful(stable) for z in probes), 384)
            good = "".join(str(z.answers[source]) for z in probes)
            bad = "".join(str(1 - int(a)) for a in good)
            self.assertEqual(evaluate("." * len(good), probes, stable, source), (0.5, 0, 384))
            best, wins, ties = evaluate(good, probes, stable, source)
            self.assertAlmostEqual(best, 0.74375)
            self.assertEqual((wins, ties), (384, 0))
            self.assertAlmostEqual(evaluate(bad, probes, stable, source)[0] + best, 1)

    def test_only_the_delivered_label_can_depend_on_the_hidden_rule(self):
        menu = list(offers(Sequence(9024)))
        for sites in ("01010101", "11110000"):
            for stable, source in WORLDS:
                new, useful = collect(menu, sites, stable, source)
                self.assertEqual(len(new), 8)
                other = collect(menu, sites, stable, 1 - source)[0]
                self.assertEqual(sum(e.reward != f.reward for e, f in zip(new, other)), useful)
                for side, e, (pair, action, _, coin, err) in zip(sites, new, menu, strict=True):
                    z = pair[int(side)]
                    answer = z.answers[source if z.marker == stable else coin]
                    self.assertEqual(
                        (e.origin, e.action, e.reward), (z.x, action, int(action == answer) ^ err)
                    )

    def test_witness_rule_sees_only_vectors_and_an_action(self):
        cases, tape = alias_case("AB")
        tree = fit(tape, [e.reward for e in tape], 2, dated=False)
        for action, tie in product((0, 1), repeat=2):
            picks = select(tree, tape, [(cases[0], cases[1], action, tie), (cases[2], cases[3], action, tie)])
            self.assertEqual(picks["witness"], "10")
            self.assertEqual(picks["random"], str(tie) * 2)

    def test_raw_pair_control_counts_complements_but_not_constant_bits(self):
        # Bits 0 and 1 are complements. Bits 0 and 2 are identical. Bit 3 never varied.
        a, b = (0, 1, 0, 0), (1, 0, 1, 0)
        broken, new_constant = (1, 1, 1, 0), (1, 0, 1, 1)
        options = [(a, broken, 0, 0), (broken, b, 1, 1), (a, new_constant, 1, 0)]
        for reward in (0, 1):
            tape = [Attempt(x, i, i ^ reward, ()) for i, x in enumerate((a, b))]
            count = broken_pairs(tape)
            self.assertEqual([count(x) for x in (a, b, broken, new_constant)], [0, 0, 2, 0])
            self.assertEqual(pair_surprises(tape, options), "100")
            self.assertEqual(set(controls(9322, tape, options)), {"pairs", *SHUFFLES})

    def test_scrambled_selector_preserves_action_specific_rewards_but_not_their_assignment(self):
        tape, _ = initial(Sequence(9025))
        original = tape.copy()
        changed = scramble(tape, np.random.default_rng(9529))
        self.assertEqual(tape, original)
        self.assertNotEqual(tape, changed)
        for e, f in zip(tape, changed, strict=True):
            self.assertEqual((e.origin, e.action, e.destination), (f.origin, f.action, f.destination))
        self.assertEqual(
            Counter((e.action, e.reward) for e in tape), Counter((e.action, e.reward) for e in changed)
        )

    def test_fresh_comparison_uses_the_same_three_choices_on_different_layouts(self):
        self.assertTrue(set(ORIGINAL).isdisjoint(FRESH))
        self.assertEqual(len(FRESH), 256)
        # Rehearse on an unrelated layout, not on any of the scored ones.
        with patch("eval.scripts.contrast_probe.FRESH", range(9026, 9027)):
            scene, tape, _, tree, menu, chosen = prepare(0, fresh=True)
        self.assertEqual(scene.block, 9026)
        options = [(a.x, b.x, move, tie) for (a, b), move, tie, _, _ in menu]
        old = select(tree, tape, options)
        self.assertEqual(
            chosen,
            {"witness": old["witness"], "random": old["random"], "pairs": pair_surprises(tape, options)},
        )
