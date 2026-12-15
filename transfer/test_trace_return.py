from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from transfer import trace_return as t


class Evidence(TestCase):
    def test_index_tamper(self):
        proof=t.json.loads((t.RESULTS/"recall-digests.json").read_bytes())
        report=t.json.loads((t.RESULTS/"recall.json").read_bytes())
        cells=t.index(report,proof)
        self.assertEqual(len(cells),96)
        with self.assertRaises(ValueError):
            t.index(report,proof[1:])

    @patch("transfer.trace_return.fork")
    @patch("transfer.trace_return.reference")
    def test_first(self,reference,fork):
        key=(3,0,2,-1)
        old=SimpleNamespace(price=.25)
        active=SimpleNamespace(price=-.125)
        reference.return_value=key,1
        home=SimpleNamespace(home=None)
        actor=SimpleNamespace(saved={key:SimpleNamespace(last=old)})
        root=SimpleNamespace(actor=actor)
        def sim(w,kind,actor):
            actor.actor.trace=[(1,0,0,False,{key:active}),(0,1,1,False,{key:active})]
            return "match",[(73,1,0,True),(27,1,0,False)]
        fork.side_effect=sim
        answer=t.changed(home,root,"visible","match")
        self.assertEqual((answer["fixes"],answer["harms"]),(1,1))
        self.assertEqual(answer["first"]["step"],1)
        with self.assertRaises(ValueError):
            t.changed(home,root,"visible","mismatch")
