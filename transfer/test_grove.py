import unittest
from copy import deepcopy
from itertools import combinations

from graph_agent.routes import ContextAgent
from transfer.grove import Grove, LAWS
from transfer.investigate import ArmAge
from transfer.sequence import Site
from transfer.weave import Account, Weave, SeparateVisits, NoFuture
from transfer.shelves import check_twins


class TestGrove(unittest.TestCase):
    def make(self,law="joint",area="scale"):
        return Grove("synthetic:grove",area,9,"stream",law)

    def test_optimum_and_wrong_harvest_charge(self):
        w=self.make()
        h=w.wants(0)
        a=[w.c,h]*40
        self.assertEqual(w.assess(a,[25,95]*40)["fee"],0)
        self.assertEqual(w.assess(a,[25,5]*40)["fee"],45)
        w=self.make("signal")
        self.assertEqual(w.assess([w.wants(0)]*80,[95]*80)["fee"],0)

    def test_remembered_terms_and_denominator(self):
        a=Account(3,1)
        a.slots=(Site(3),Site(3))
        a.trial.best=0
        a.plain.previous=0
        # Coarse command 2 restores both, but the lucrative identity
        # of the next action is not supplied in advance.
        for i,page in enumerate(a.slots):
            low=[.05,.05,.25]
            high=low.copy()
            low[i],high[i]=.45,.95
            page.rates=lambda x=low,y=high:(x,[x,x,y])
        for bit in (0,1):
            immediate=a.quote([bit],True,False)
            full=a.quote([bit],True,True)
            self.assertEqual(immediate.index(max(immediate)),bit)
            self.assertAlmostEqual(full[2],.25+.9*.95)
            self.assertEqual(full.index(max(full)),2)

    def test_common_predecessor_vs_local(self):
        for connected in (True,False):
            account=Account(3,1)
            account.slots=(Site(3),Site(3))
            account.book((0,None,0,.2),0,connected)
            account.book((1,0,1,.4),0,connected)
            account.book((0,1,2,.6),0,connected)
            site=account.slots[0]
            self.assertEqual(site.rows[int(connected)].trials[2],1.)
            self.assertEqual(site.rows[int(not connected)].trials[2],0.)

    def test_no_marker_exact_arm_age(self):
        x,y=Weave(6,3,3,73),ArmAge(6,3,3,73)
        for i in range(513):
            data=(0,1,0,.5,1,0)
            self.assertEqual(x.step(data),y.step(data))
            obs=(0,1,0,((i*i)%11)/10,1,0)
            x.learn(obs)
            y.learn(obs)
        self.assertEqual(x.pairs,())
        self.assertEqual(x.tick,513)
        page=next(iter(x.pages.values()))
        self.assertEqual(page.trial.pooled.total,514)
        self.assertEqual(len(page.history),128)

    def test_treatment_does_not_change_script(self):
        cases=[]
        for law in LAWS:
            w=self.make(law,"coin")
            cases.append(w)
        for x,y in combinations(cases,2):
            for k in ("inputs","cycles","words","draws","v","seed","favorites","harvest","c"):
                self.assertEqual(getattr(x,k),getattr(y,k))

    def test_copy_paid_and_counterfactual(self):
        for ctor in (Weave,SeparateVisits,NoFuture):
            histories=[]
            for law in ("joint","signal"):
                w=self.make(law,"four")
                r=w.external("x",{"x":ctor})
                tape=r["tapes"]
                self.assertEqual(w.external("x",{},tape)["score"],r["score"])
                cases=tape[2]
                self.assertGreaterEqual(len(cases),1)
                self.assertTrue(all(1<=len(q[1])==len(q[2]) for q in cases))
                drift=deepcopy(tape)
                drift[2][0][0]+=1
                with self.assertRaises(ValueError):
                    w.external("x",{},drift)
                histories.append((tape[0],bytes.fromhex(tape[1])))
            check_twins(*histories)

    def test_context_copy_supported(self):
        w=self.make()
        r=w.external("x",{"x":ContextAgent})
        self.assertEqual(r["score"],w.external("x",{},r["tapes"])["score"])
