import unittest

from transfer.market import Market


class Fixed:
    def __init__(self,n,k,v,seed):
        self.t=-1
        self.k=k

    def step(self,x):
        self.t+=1
        return self.t%self.k

    def learn(self,x):
        pass


class MarketTests(unittest.TestCase):
    def test_paid_and_fresh(self):
        for area in ("ink","rain"):
            for law in ("recall","display"):
                a,b=[Market("test-only",area,-5,t,law) for t in ("now","later")]
                left,right=[w.external("cycle",dict(cycle=Fixed)) for w in (a,b)]
                self.assertEqual(a.events,b.events)
                self.assertNotEqual(left["tapes"][1],right["tapes"][1])
                self.assertEqual(left["score"],right["score"])
                self.assertEqual(a.external("cycle",{},saved=left["tapes"]),left)
                left["tapes"][1][0]=.7
                with self.assertRaises(ValueError):
                    a.external("cycle",{},saved=left["tapes"])

    def test_same_until_action(self):
        a,b=[Market("test-only","rain",-1,"later",l) for l in ("recall","display")]
        x,y=[w.external("cycle",dict(cycle=Fixed)) for w in (a,b)]
        self.assertIsNotNone(a.informed)
        self.assertLessEqual(a.fork,a.informed)
        self.assertEqual(a.informed,b.informed)
        end=a.informed+1
        self.assertEqual(x["tapes"][1][:end],y["tapes"][1][:end])
        self.assertLessEqual(x["score"]["first"]+y["score"]["first"],100)

    def test_restoration(self):
        w=Market("test-only","ink",-1,"now","recall")
        a,b,c=w.arms
        self.assertEqual([w.demand(0,c,x) for x in (a,b,c)],[95,5,25])
        self.assertEqual([w.demand(1,a,x) for x in (a,b,c)],[5,45,25])


class ControlTests(unittest.TestCase):
    def test_comparison(self):
        from transfer.current import Current
        from transfer.bearer import Bearer,Carrier
        for factory in (Current,Bearer,Carrier):
            a=factory(3,2,1)
            x=(0,.5,1)
            for i in range(320):
                self.assertIn(a.step(x),(0,1))
                self.assertEqual(a.pending[:2],a.guide.pending[:2])
                self.assertEqual(a.resolution.receipt_odds is None,factory is Carrier)
                x=(i%2,float(i%3==0),int(i%4==0))
                a.learn(x)
            self.assertEqual(a.guide.now,320)
            self.assertIsNone(a.pending)
            if factory is Carrier:
                self.assertFalse(hasattr(a,"sites"))

    def test_export_only_selected_bill(self):
        from transfer.current import Extension
        from transfer.bearer import Accounts
        for factory in (Accounts,Extension):
            g=factory(3,2,1)
            for i in range(260):
                key=(i%2,)
                page,signs=g.open(key)
                g.record(key,i%2,.5,signs)
            page=g.pages[(0,)]
            page.origin=(1,)
            self.assertIs(next(g.donors((1,))).test,page.ledger[(1,) if factory is Accounts else None].trial)
