import unittest

from transfer.escrow import inspect,truth
from transfer.forecast import Forecast
from transfer.test_bargain import Mini


class Test(unittest.TestCase):
    def test_no_effect_on_life(self):
        for law in ("carry","trick"):
            w=Mini("control","short",-8,"inverted",law)
            data=w.external("stub",{"stub":Forecast})
            counts=inspect(w,data["tapes"])
            self.assertEqual(len(counts),10)
            for k in ("paid","prices"):
                self.assertEqual(counts[k],counts[k+"_sham"])
            self.assertEqual(sum(x["loss"] for x in counts["paid"].values())/len(w.events),
                             data["score"]["loss"])
            self.assertTrue(all(row["aim"]==row["n"] for row in counts["prices_state"].values()))
