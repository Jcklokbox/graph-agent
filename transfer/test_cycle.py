from copy import deepcopy
from unittest import TestCase

from transfer.cycle import Cycle
from transfer.test_mirror import FixedAction


class TestRoles(TestCase):
    def make(self):
        return Cycle("test-only-cycles","reed",0,"lure","axis_free_joint")

    def test_equal_nonpayment_histories(self):
        w = self.make()
        tapes, row = w.play(FixedAction)
        self.assertEqual(len(tapes),3)
        self.assertEqual(row["turns"],3*w.field.total)
        self.assertEqual(w.trials[0].frames,w.trials[1].frames)
        self.assertEqual(w.trials[1].frames,w.trials[2].frames)
        self.assertEqual(tapes[0][1][:w.one],tapes[1][1][:w.one])
        self.assertEqual(tapes[1][1][:w.two],tapes[2][1][:w.two])
        self.assertNotEqual(tapes[0][1][w.one:w.two],tapes[1][1][w.one:w.two])
        self.assertNotEqual(tapes[1][1][w.two:],tapes[2][1][w.two:])
        self.assertEqual((tapes,row),w.pair(saved=tapes))

    def test_reject_early_divergence_and_missing_branch(self):
        w = self.make()
        tapes, _ = w.play(FixedAction)
        forged = deepcopy(tapes)
        forged[2][0] = "1" + tapes[2][0][1:]
        with self.assertRaisesRegex(ValueError,"Divergence before"):
            w.pair(saved=forged)
        with self.assertRaisesRegex(ValueError,"All three"):
            w.pair(saved=tapes[:2])

    def test_correct_labels_and_unaffected_guard(self):
        w = self.make()
        row = w.metric(w.want,[50.,50.,50.])
        for k,v in row.items():
            if k not in ("turns","earned"):
                self.assertEqual(v,100.)
        self.assertEqual(row["earned"],50.)
        inert = w.metric([w.want[0]]*3,[50.,50.,50.])
        self.assertEqual(inert["all_six"],0.)
        self.assertEqual(inert["guard"],100.)
        self.assertEqual(inert["returned"],100.)
        self.assertEqual(inert["switch_effect"],0.)
        self.assertEqual(inert["return_effect"],0.)
