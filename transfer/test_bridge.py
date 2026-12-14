"""An address change is not a new life or an excuse for free purchases."""
from random import Random
from unittest import TestCase

from graph_agent.routes import ContextAgent
from transfer.bridge import Bridge, Veil
from transfer.quotient import direction


def screen(word, value):
    bits = tuple((word >> j) & 1 for j in range(5))
    return bits[:2]+(value,)+bits[2:]


def trial(test, kind, words, expected):
    replay = []
    learner = kind(6,3,2,57)
    base = ContextAgent(6,3,2,57)
    for i,(p,q) in enumerate(zip(words,words[1:])):
        x,y = screen(p,(i%11)/10), screen(q,((i+1)%11)/10)
        a = learner.step(x)
        if i < 64 or expected is None:
            test.assertEqual(a,base.step(x))
            replay.append(base.last_decision.ordinary.forecast[a])
            base.learn(y)
        learner.learn(y)
        test.assertEqual(learner.model.events,i+1)
        if i==63:
            test.assertEqual(learner.mask,expected)
            test.assertEqual([r[3] for r in learner.model.trail],replay[-32:])
            test.assertEqual(learner.model.rng.getstate(),base.rng.getstate())
            if kind.retain:
                test.assertEqual(learner.model.views.weights,base.views.weights)
    return learner


class BridgeTest(TestCase):
    def test_exact_when_unpaired(self):
        agent = trial(self,Bridge,list(range(32))*9,None)
        self.assertIsNone(agent.prefix)
        self.assertEqual(agent.inspection,256)

    def test_payment_and_clock_survive_pairing(self):
        support = [0,1,2,4,8,7,10]
        words = support+[x^21 for x in support]
        self.assertEqual(direction(w[:2]+w[3:] for w in (screen(x,0) for x in words)),21)
        Random(97).shuffle(words)
        for policy in (Bridge,Veil):
            agent = trial(self,policy,words*6,21)
            self.assertEqual(len(agent.model.sites),len(support))
            self.assertIsNone(agent.prefix)
            with self.assertRaises(RuntimeError):
                agent.learn(screen(5,.4))
            with self.assertRaises(ValueError):
                agent.step(screen(words[-1]^21,.4))
            agent.step(screen(words[-1],.4))
            with self.assertRaises(RuntimeError):
                agent.step(screen(words[-1],.4))
