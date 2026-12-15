from unittest import TestCase

from transfer.stipend import Stipend,split
from transfer.harbor import Harbor
from transfer.test_debate import Fixed


class Controls(TestCase):
    def test_tip(self):
        for p in (18,23,27,32):
            a,b=split(p,"tip")
            self.assertGreater(.75*b,a)
            self.assertEqual((a,b),(split(p,"small")[0],p-a))
            self.assertEqual((a,-b),split(p,"fee"))
            self.assertEqual((p,0),split(p,"full"))

    def test_bills(self):
        roster={"fixed":Fixed}
        for direction,key in (("keep","flat"),("swap","silent")):
            tapes={}
            for mode in ("full","small","tip","fee"):
                w=Stipend("stub:payments","short",0,direction+"_"+mode,"carry")
                row=w.external("fixed",roster)
                self.assertEqual(row,w.external("fixed",{},row["tapes"]))
                tapes[mode]=row["tapes"][1]
                if mode=="full":
                    old=Harbor("stub:payments","short",0,key,"carry")
                    self.assertEqual(row,old.external("fixed",roster))
            self.assertEqual(len({x[:w.on+min(w.delays)] for x in tapes.values()}),1)
            self.assertTrue(all(a<=b<=c for a,b,c in
                                zip(tapes["fee"],tapes["small"],tapes["tip"],strict=True)))
            self.assertEqual(len(set(tapes.values())),4)
