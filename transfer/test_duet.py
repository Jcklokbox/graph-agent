from unittest import TestCase
from transfer.duet import Open,Duet,Purse,Ordinary
from transfer.cleared import Cleared
from transfer.desk import Teller
from transfer.lagbook import Link


class Votes(TestCase):
    def test_issued_price(self):
        for cls in (Open,Duet,Purse,Ordinary):
            a=cls(4,2,3,1)
            q=Link(20.,.2,2,0,0,0)
            a.links=(q,)
            x=(1,0,1,.5)
            a.prepare()
            ballot=a.votes[a.role(q)]
            self.assertEqual(len(ballot.weights),6)
            ballot.weights=dict.fromkeys(ballot.weights,0.)
            ballot.weights[1,1]=1.
            action=a.step(x)
            self.assertEqual(action,0)
            self.assertEqual(a.pending[3],-.75)
            self.assertEqual(a.paid_terms(a.pending[2])[0].column,1)
            self.assertIs(a.links[0],q)
            if isinstance(a,Cleared):
                self.assertAlmostEqual(a.dates.due[2][0],.05)
            if isinstance(a,Teller):
                self.assertIsNone(a.book.pending)
            a.learn(x)
            self.assertEqual(a.steps,1)
            self.assertIsNone(a.pending)

    def test_same_outcome(self):
        a=Duet(4,2,3,4)
        q=Link(30.,.22,3,0,1,-1)
        a.links=(q,)
        a.prepare()
        a.votes[a.role(q)].weights={(2,1):1.}
        self.assertIs(a.contract(q,(1,-1,1)),q)
        self.assertIs(a.contract(q,(1,1,-1)),q)
        self.assertEqual(a.contract(q,(1,-1,-1)).column,2)
