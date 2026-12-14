import unittest
from copy import deepcopy

from field_panel import worlds
from transfer.form import Formed
from transfer.lagmark import LastMark,LagMark
from transfer.postmark import Postmark,PLAN
from transfer.screened import Screen


class Check(unittest.TestCase):
    def test_identical(self):
        for task in PLAN["tasks"]:
            u,v=[Postmark("toy","toy",-2,task,k) for k in ("stamp","recent")]
            self.assertEqual(u.frames,v.frames)
            self.assertEqual(u.coins,v.coins)
            for t in u.responses:
                if t<v.offer:
                    self.assertEqual(u.responses[t],v.responses[t])
                else:
                    self.assertEqual(u.responses[t]^v.responses[t],u.frames[t-2][u.j]^u.frames[t-1][u.j])
            for name in (Formed,LagMark,LastMark):
                data=u.external("m",{"m":name})
                b=v.external("m",{"m":name})
                self.assertEqual([s[:j] for s,j in zip(data["tapes"],(83,82,4))],
                                 [s[:j] for s,j in zip(b["tapes"],(83,82,4))])
                self.assertEqual(data["score"],u.external("m",{},data["tapes"])["score"])
                self.assertEqual(data["score"]["probe_moves"],12)
                corrupt=deepcopy(data["tapes"])
                corrupt[1]=str(1-int(corrupt[1][0]))+corrupt[1][1:]
                with self.assertRaises(ValueError):
                    u.external("m",{},corrupt)

    def test_original(self):
        t=worlds.Tape("toy",-2,"gap")
        z=Postmark("toy","toy",-2,"rain","known")
        model=Formed(13,2,12,t.actor_seed)
        original=worlds.play(t,"live",Screen(model,"field:display:one:toy:-2:gap","rain"),"m")
        row=z.external("m",{"m":Formed})
        self.assertEqual(row["tapes"][:2],[original["actions"],original["rewards"]])

    def test_features(self):
        for cls in (LagMark,LastMark):
            m=cls(4,2,1,5)
            old=(1,0,1)
            m.history.append(old)
            m.history.appendleft((0,1,1))
            self.assertEqual(tuple(m.signals((0,0,0)))[3:6],old)
            m.step((0,.5,1,1))
            with self.assertRaises(ValueError):
                m.step((0,.5,1,1))
            with self.assertRaises(ValueError):
                m.learn((0,.5,1,1))
