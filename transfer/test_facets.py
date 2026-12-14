from itertools import product
from unittest import TestCase

from transfer.facets import CUTS, Combined, Facets, READING, independent
from transfer.world import Mirror


class TestFactors(TestCase):
    def test_all_partitions_modulo_complements(self):
        cells = tuple(product((0, 1), repeat=2))
        functions = {tuple(pair in subset for pair in cells) for subset in CUTS}
        for k in (0, 1):
            functions.add(tuple(bool(pair[k]) for pair in cells))
        not_constant = set(product((False,True), repeat=4)) - {(False,)*4,(True,)*4}
        self.assertEqual(len(CUTS), 5)
        self.assertEqual(functions | {tuple(not x for x in col) for col in functions}, not_constant)

    def test_irrelevant_coordinate_and_polarity(self):
        common = [(0,0,0),(0,1,1),(1,0,1),(1,1,0)]
        words = [x+(b,) for x in common for b in (0,1)] * 8
        self.assertEqual(independent(words), 3)
        self.assertEqual(independent([(1-x[3],)+x[:3] for x in words]), 0)
        self.assertIsNone(independent([x[:3]+(1,) for x in words]))

    def test_price_belongs_to_previous_reading(self):
        book = Facets(2, True)
        book.arrive(1)
        book.arrive(0)
        book.close([((0,0),0,.8,.5), ((1,0),1,.2,.5)],.95)
        (_, off), (_, on) = book.bills["now"].by_mark[READING]
        self.assertEqual(off.row.trials,[0,0])
        self.assertEqual(on.row.trials,[1,0])
        self.assertNotIn(READING, book.decorate(0))
        book.arrive(1)
        book.close([((0,0),1,.1,.5)],.95)
        self.assertEqual(off.row.trials,[0,1])
        self.assertIn(READING, book.decorate(1))

    def test_one_paid_command_per_tick(self):
        w = Mirror("test-only", "reed", 0, "early", "joint")
        tape, _ = w.play(Combined)
        for agent, (act, _) in zip(w.trials, tape, strict=True):
            self.assertEqual(len(act), agent.model.events)
            self.assertEqual([sum(s.count[a] for s in agent.model.sites.values()) for a in range(2)],
                             [act.count(str(i)) for i in range(2)])
