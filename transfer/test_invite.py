from itertools import product
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
import gzip
import json

from transfer.invite import Invite,PLAN,CHANGES,optimum,paired
from transfer.lagbook import Link
from transfer.prospect import Prospect,Pocket,Snapshot
from transfer.station import Archive


class Plain:
    def __init__(self,n,a,v,seed):
        self.history=Archive(n-1,16)
        self.v=v

    def step(self,x):
        row=tuple(2*v-1 for j,v in enumerate(x) if j!=self.v)
        self.history.past.appendleft(row)
        return 0

    def learn(self,y):
        pass


class Tests(TestCase):
    def test_unique_direction(self):
        for p,k,z,t,d in CHANGES:
            for law,sign in (("add",1),("cross",-1)):
                def value(a):
                    return abs(24*sign*k*(a==p)+26*(z if d else t))
                best=optimum((p,k,z,t,d),law)
                self.assertEqual(value(best)-value(-best),24)

    def test_meeting(self):
        plan=dict(PLAN,namespace="unit:invitation",areas=("short",),calendars=(4,),methods=("plain",))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for law in PLAN["laws"]:
                args="short",4,"free",law
                w=Invite(plan["namespace"],*args)
                row=w.external("plain",{"plain":Plain})
                self.assertEqual(row,w.external("plain",{},row["tapes"]))
                payload=[["key",*args,"plain"],row]
                (root/f"short-4-free-{law}-plain.json.gz").write_bytes(gzip.compress(json.dumps(payload).encode()))
            self.assertEqual(paired(root,plan,"key")["edits"],40)
            row["tapes"][1]=str(1-int(row["tapes"][1][0]))+row["tapes"][1][1:]
            with self.assertRaises(ValueError):
                w.external("plain",{},row["tapes"])

    def test_projection(self):
        for cls in (Prospect,Pocket,Snapshot):
            actor=cls(6,2,5,3)
            # Sign 2 pays if gate 0; sign 3 last marked by bit 4 pays if gate 1.
            actor.links=(Link(20,.24,3,2,0,1),Link(20,.26,11,58,1,1))
            actor.columns=(0,1,2,58)
            # (2 + 2*4 + 1) * 5 + 3 = 58
            actor.history.past.appendleft((-1,-1,-1,-1,1))
            actor.history.past.appendleft((-1,-1,-1,1,-1))
            on=1,1,1,None,None
            off=-1,1,1,None,None
            self.assertAlmostEqual(actor.next_price(on,off),.24 if cls is Snapshot else -.24)
            actor.history.past.appendleft((-1,-1,-1,1,1))
            self.assertAlmostEqual(actor.next_price(on,off),.24)
