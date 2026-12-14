from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from transfer.direct import Immediate, Pool, Tender, earned
from transfer.study import checked


class DirectControls(TestCase):
    def test_only_one_choice_updates_the_ledger(self):
        for factory,size in ((Immediate,2),(Pool,1)):
            a = factory(3,3,1,71)
            for x in ((1,.5,0),(0,.3,1),(1,.7,0)):
                a.step(x)
                with self.assertRaises(RuntimeError):
                    a.step(x)
                a.learn(x)
            self.assertEqual(len(a.rows),size)
            self.assertEqual(sum(r.t for r in a.rows.values()),3)
            with self.assertRaises(RuntimeError):
                a.learn((1,.5,0))

    def test_predict_before_collecting(self):
        a=Tender(3,2,2,42)
        x=(1,0,.5)
        a.step(x)
        p,q=a.old[1,0]
        self.assertLess(max(abs(z-w) for z,w in zip(p,q,strict=True)),1e-12)
        a.learn((1,0,1.))
        a.step((1,0,1.))
        self.assertLess(max(map(abs,a.gains[1,0])),1e-12)
        pred,null=a.old[1,0]
        self.assertEqual(a.chosen,[2,0,0])
        a.learn((1,0,.3))
        self.assertLess(max(map(abs,a.gains[1,0])),1e-12)
        a.step((1,0,.3))
        for actual,p,q in zip(a.gains[1,0],pred,null,strict=True):
            self.assertAlmostEqual(actual,earned(.3,p,q))

    def test_key_revision_resets_unearned_credit(self):
        a=Tender(3,2,2,42)
        a.select=lambda words:0
        a.attempts=(4,)
        a.mask=1
        a.origins={}
        for i in range(4):
            a.step((i%2,0,.5))
            a.learn(((i+1)%2,0,.5))
        self.assertFalse(a.old)
        self.assertFalse(a.gains)
        self.assertEqual(sum(a.chosen),4)
        self.assertEqual(a.events,4)
        self.assertEqual(a.trail[0][0],(0,))

    def test_one_charge_checks_both_phase_receipts(self):
        a=dict(study="tiny", revision="same", summary_sha256="one", repriced_steps=100,
               repeated=0,made=4,elapsed_s=1.,generated_steps=100,probe_cpu_s=.1,end="first")
        b={**a, "repeated":2, "made":0, "generated_steps":50, "end":"second"}
        with redirect_stdout(StringIO()), patch("transfer.study.run",side_effect=[a,b]):
            result=checked("tiny",1,None)
        self.assertEqual((result["generated_steps"],result["repeated"],result["end"]),(150,2,"second"))
        for k,v in (("revision","other"),("summary_sha256","other"),("repeated",0),("made",1)):
            with self.assertRaises(ValueError), patch("transfer.study.run",side_effect=[a,{**b,k:v}]):
                checked("tiny",1,None)
