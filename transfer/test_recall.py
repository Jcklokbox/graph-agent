from copy import deepcopy
from unittest import TestCase

from transfer.recall import PLAN,Recall,SPAN
from transfer.test_tour import Reader
from transfer.tour import Tour


class Check(TestCase):
    def test_paired(self):
        args=(PLAN["namespace"],"short",1,"narrow","trick")
        controls=Tour(*args).external("trace",{"trace":Reader})
        root=Recall(*args)
        prices=root.external("recurrent",{"recurrent":Reader})
        self.assertEqual(set(prices["score"]),{*PLAN["fields"],"turns"})
        self.assertEqual(0,prices["score"]["four"])
        self.assertEqual(0,prices["score"]["causal"])
        self.assertEqual(0,prices["score"]["reversed"])
        self.assertEqual(prices["score"]["probe_moves"]-controls["score"]["probe_moves"],5*(SPAN+11))
        self.assertEqual(prices,root.external("recurrent",{},prices["tapes"]))
        data=deepcopy(prices["tapes"])
        extras=data["home"].pop()
        self.assertEqual(data,controls["tapes"])
        for k,(a,b) in extras.items():
            self.assertEqual(data["home"][0][:len(a)],a)
            if k!="clear":
                self.assertNotEqual(data["home"][1][:len(b)],b)
        wrong=deepcopy(prices["tapes"])
        bills=wrong["home"][3]["both"]
        bills[1]=str(1-int(bills[1][0]))+bills[1][1:]
        self.assertRaises(ValueError,root.external,"recurrent",{},wrong)
