import unittest

from transfer.rotation import Rotation
from transfer.sequence import Flat


def model(law,mode="first",area="four"):
    return Rotation("test:fickle",area,4,mode,law)


class RotationTests(unittest.TestCase):
    def test_preconditions(self):
        for mode in ("first","last"):
            for original,changed in (("live","release"),("free","onset")):
                a,b=model(original,mode),model(changed,mode)
                self.assertEqual(a.inputs,b.inputs)
                self.assertEqual(a.draws,b.draws)
                self.assertEqual(a.cycles,b.cycles)
                for j,(_,t,z) in enumerate(a.cycles):
                    for act in range(a.k):
                        for prev in range(a.k):
                            x,y=a.charge(t,act,prev),b.charge(t,act,prev)
                            self.assertEqual(x!=y,j>=a.cut and act==a.wants(z) and prev!=a.c)

    def test_common_history(self):
        for region in ("scale","coin","four"):
            for before,now in (("live","release"),("free","onset")):
                a,b=model(before,area=region),model(now,area=region)
                x,y=(w.external("flat",{"flat":Flat}) for w in (a,b))
                k=x["score"]["onset"]
                self.assertEqual(k,y["score"]["onset"])
                t=len(x["tapes"][0])
                if not x["score"]["absent"]:
                    t=a.mail[a.cycles[a.cut+k][1]]
                    self.assertNotEqual(x["tapes"][1][2*t:2*t+2],y["tapes"][1][2*t:2*t+2])
                self.assertEqual(x["tapes"][1][:2*t],y["tapes"][1][:2*t])
                self.assertEqual(x["tapes"][0][:t+1],y["tapes"][0][:t+1])
                for w,r in ((a,x),(b,y)):
                    self.assertEqual(w.external("",{},saved=r["tapes"])["score"],r["score"])
