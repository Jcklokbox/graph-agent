"""Anonymous API checks on synthetic sequences."""
from random import Random
from math import nan
from unittest import TestCase

from transfer.coherent import LongList
from transfer.worker import Worker


class WorkerTests(TestCase):
    def test_shape(self):
        for shape in ((1,2,0),(3,3,1),(3,2,3),(18,2,2),(2,2,-1)):
            with self.assertRaises(ValueError):
                Worker(*shape)
        worker=Worker(4,2,1,7)
        with self.assertRaises(ValueError):
            worker.decision()
        for row in ((1,0,0),(1,1,1,2),(1,nan,1,1),(1,-.01,1,0)):
            with self.assertRaises(ValueError):
                worker(row)
        self.assertEqual(worker.steps,0)
        self.assertIsNone(worker.pending)
        worker((1,.7,1,0))
        record=worker.decision()
        with self.assertRaises(ValueError):
            worker((1,nan,1,0))
        self.assertEqual(record,worker.decision())
        worker.learn((1,0,0,1))
        with self.assertRaises(ValueError):
            worker.decision()

    def test_equivalence(self):
        seen=Random(7)
        timed=Worker(4,2,1,11)
        fast=Worker(4,2,1,11,batched=True)
        plain=LongList(4,2,1,11)
        payment=.33
        for i in range(768):
            s,t,u=(seen.randrange(2) for _ in range(3))
            frame=(s,payment,t,u)
            if i:
                timed.learn(frame)
                plain.learn(frame)
            command=timed.step(frame)
            self.assertEqual(command,plain.step(frame))
            self.assertEqual(command,fast(frame))
            self.assertEqual(timed.decision(),fast.decision())
            self.assertEqual(command,timed.decision()["action"])
            payment=.9 if command==s else .05
        self.assertTrue(timed.decision()["terms"])
