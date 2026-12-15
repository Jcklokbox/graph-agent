from collections import Counter
from random import Random
import unittest
from math import log

from graph_agent.routes import log_marginal
from transfer.form import PatternBook
from transfer.rekey import conditional,ReplayBook,SerialBook


class Test(unittest.TestCase):
    def test_conditional(self):
        g=Random(2026)
        for k in (8,26,64):
            for _ in range(8):
                seq=tuple(g.randrange(2) for i in range(k))
                table=Counter(zip(seq,seq[1:],seq[2:]))
                score=(k-3)*log(2)
                for i in range(2):
                    for j in range(2):
                        n=table[i,j,1]
                        score+=log_marginal(n,n+table[i,j,0])
                code=sum(z<<i for i,z in enumerate(seq))
                self.assertAlmostEqual(score,conditional(code,k))

    def test_stable_records(self):
        base=ReplayBook(4,2)
        old=PatternBook(4,2)
        rng=Random(177)
        for i in range(256):
            bits=(1,-1,-1,rng.choice((-1,1)))
            action=rng.randrange(2)
            payment=rng.choice((.2,1.,.5,0.))
            for bank in (base,old):
                bank.quote(bits)
                bank.pay(action,payment)
            self.assertEqual(base.subset,old.subset)
            self.assertEqual(base.root.trials,old.root.trials)
            self.assertEqual(base.root.wins,old.root.wins)
        self.assertEqual(len(base.archive),128)
        base.subset=(0,)
        base.restore()
        self.assertEqual(len(base.cache),1)
        self.assertEqual(len(next(iter(base.cache.values())).past),64)
        self.assertEqual(len(base.recent),16)

    def test_reference(self):
        rng=Random(14)
        source=SerialBook(3,2)
        class Direct(PatternBook):
            def identity(self,word):
                return ((1,word[1]),)
        reference=Direct(3,2)
        for i in range(96):
            bits=tuple(rng.choice((-1,1)) for k in range(3))
            action=rng.randrange(2)
            payment=rng.choice((0.,1.,.3))
            for bank in (reference,source):
                bank.quote(bits)
                bank.pay(action,payment)
        source.subset=(1,)
        source.restore()
        for k,u in reference.cache.items():
            v=source.cache[k]
            self.assertEqual((u.last,u.past),(v.last,v.past))
            for name in ("direct","tail"):
                for attr in ("wins","trials","missed","survival","slack"):
                    self.assertEqual(getattr(getattr(u,name),attr),getattr(getattr(v,name),attr))
