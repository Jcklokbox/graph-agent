import unittest
from random import Random
from transfer.parcel import Parcel,LAWS
from transfer.sequence import Flat


class _Fixed:
    def __init__(self,n,k,v,seed):
        self.rng=Random(seed)
        self.k=k

    def step(self,x):
        return self.rng.randrange(self.k)

    def learn(self,y):
        pass


def case(law,area="four",index=0):
    return Parcel("unit:exchange",area,index,"exchange",law)


class ParcelTests(unittest.TestCase):
    def test_move_delays_the_actual_coin(self):
        for area in ("scale","coin","four"):
            for first in ("first","last"):
                left,right=(case(first+"_"+when,area) for when in ("now","later"))
                x,y=(w.external("script",{"script":_Fixed}) for w in (left,right))
                self.assertEqual(left.inputs,right.inputs)
                self.assertEqual(left.draws,right.draws)
                self.assertEqual(x["tapes"][0],y["tapes"][0])
                self.assertEqual(x["score"],y["score"])
                original=list(bytes.fromhex(x["tapes"][1]))
                shifted=list(bytes.fromhex(y["tapes"][1]))
                for t,j in left.mail.items():
                    self.assertTrue(2<=j-t<=4)
                    self.assertEqual(left.inputs[t],0)
                    self.assertEqual(left.inputs[j],8)
                    original[t],original[j]=original[j],original[t]
                self.assertEqual(shifted,original)

    def test_first_distinguishing_charge(self):
        for mode in ("now","later"):
            for area in ("scale","coin","four"):
                left,right=(case(what+"_"+mode,area) for what in ("first","last"))
                x,y=(w.external("human",{"human":Flat}) for w in (left,right))
                delay=x["score"]["onset"]
                self.assertEqual(delay,y["score"]["onset"])
                tick=len(x["tapes"][0])
                if not x["score"]["absent"]:
                    tick=left.cycles[left.cut+delay][1]
                    if left.later:
                        tick=left.mail[tick]
                    self.assertNotEqual(x["tapes"][1][2*tick:2*tick+2],y["tapes"][1][2*tick:2*tick+2])
                self.assertEqual(x["tapes"][1][:2*tick],y["tapes"][1][:2*tick])
                self.assertEqual(x["tapes"][0][:tick+1],y["tapes"][0][:tick+1])

    def test_intervention_and_grading(self):
        for law in LAWS:
            w=case(law)
            r=w.external("human",{"human":Flat})
            t=r["tapes"]
            self.assertEqual(r["score"],w.external("",{},saved=t)["score"])
            self.assertTrue(t[2])
            j,branches=t[2][0]
            _,a,b=w.pairs[j]
            m=2*a+b
            branches[m]=branches[m][:-1]+str((int(branches[m][-1])+1)%w.k)
            with self.assertRaisesRegex(ValueError,"Sham drift"):
                w.external("",{},saved=t)

    def test_known_strategy_finite_bound(self):
        w=case("first_now")
        price=[]
        choices=[]
        last=None
        for j,(_,t,z) in enumerate(w.cycles):
            a=w.wants(z) if last==w.c else w.c
            price.append(w.charge(t,a,last))
            choices.append(a)
            last=a
        # A 64-visit window can begin with one additional ripe site.
        # The finite-horizon planner may also spend at its final visit.
        row=w.assess(choices,price)
        self.assertEqual(row["late"],60)
        self.assertIn(round(row["fee"]*64),[0,20])
        self.assertEqual(row["conflict"],100)
        self.assertEqual(row["miss"],0)
