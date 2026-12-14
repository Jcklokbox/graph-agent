import unittest
from transfer.lagbook import Link
from transfer.risk import Alarm,Frugal,Margin,Greedy
from transfer.pulse import Pulse
from transfer.junction import Junction


class Bills(unittest.TestCase):
    def test_price(self):
        a=Margin(5,2,2,7)
        self.assertEqual(a.command_mean(0),0)
        self.assertTrue(0<a.command_mean(.01)<a.command_mean(.3)<1)
        self.assertEqual(a.command_mean(.1),-a.command_mean(-.1))

    def test_retire_only_the_suspect_bill(self):
        a=Alarm(5,2,2,7)
        a.links=(Link(10.,.25,2,0,0,0),Link(9.,.1,4,2,0,0))
        before=a.payments.copy()
        for i in range(50):
            a.check([(2,0,.25)],0)
        self.assertIsNot(a.payments[2],before[2])
        self.assertIs(a.payments[4],before[4])
        self.assertEqual(a.epoch[2],1)
        self.assertEqual(len(a.repairs),1)
        self.assertEqual(a.links,())

    def test_queue(self):
        a=Alarm(5,2,2,7)
        a.links=(Link(10.,.25,2,0,0,0),)
        seen=[]
        a.check=lambda p,v:seen.append((p,v))
        for i in range(18):
            cmd=a.step((1,1,0,1,0))
            if not i:
                first=cmd
            a.learn((1,0,i%2,0,1))
            self.assertEqual(len(seen),max(0,i-14))
        self.assertEqual(seen,[([],0),([],1),([(2,0,(2*first-1)*.25)],0)])

    def test_compatible_worlds(self):
        for world,conditions in ((Pulse,("fast",-1,"mixed","flip")),
                                 (Junction,("long",-2,"straight","trick"))):
            short=type("Toy",(world,),{"count":1280})
            for learner in (Greedy,Frugal,Margin,Alarm):
                w=short("unit",*conditions)
                r=w.external("x",{"x":learner})
                self.assertEqual(r["score"],w.external("x",{},r["tapes"])["score"])

    def test_nonempty_repair_log(self):
        class ForcedRepair(Alarm):
            def __init__(self,*args):
                super().__init__(*args)
                self.repairs.extend(((1,3),(2,11)))
        class Mini(Pulse):
            count=1280
        w=Mini("regression","slow",-7,"mixed","hold")
        r=w.external("x",{"x":ForcedRepair})
        self.assertGreaterEqual(r["extra"]["resets_weak"],1)
