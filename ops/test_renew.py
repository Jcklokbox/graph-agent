"""Exercise successor states and timing. No external service or real session."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from ops import period
from ops.renew import bounds,check,successor,window


class Succession(TestCase):
    def setUp(self):
        self.old=dict(id="old",branch="research/test",product="b"*40,state="closed",
                      exposure="open-only",save_seconds=2100,record="record.md")
        self.name="test-2"
        self.first="2027-01-01T08:00:00Z"
        self.end="2027-01-01T08:45:00Z"
        self.at=period.utc("2027-01-01T09:00:00Z")
        nonce="3"*32
        claim=f"ga-review-v2/{self.name}/{self.first}/{self.end}/1001/{nonce}"
        self.ticket=dict(status="open",start=self.first,end=self.end,digest=sha256(claim.encode()).hexdigest())
        self.row=successor(self.old,"a"*40,self.name,"2027-01-01T07:00:00Z","2027-01-01T12:00:00Z",1200,self.ticket)
        self.finished=dict(status="early",offset=1001,nonce=nonce,complete=True,ready="2027-01-01T08:17:00Z",
                           answered="2027-01-01T08:17:13Z",next_spend="2027-01-01T08:18:30Z")
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)
        self.body=self.path/"record.md"
        self.note()

    def note(self,mode=None):
        self.body.write_text("## Opening test-2\n"+(f"### Review test-2 · {mode}\n" if mode else ""))

    def verify(self,at=None):
        bounds(self.row,self.path,at or self.at,period.utc,period.outcome)

    def test_timed_evidence(self):
        self.verify(period.utc(self.first))
        self.ticket.update(self.finished)
        with self.assertRaisesRegex(ValueError,"missing unique"):
            self.verify()
        self.note("early")
        self.verify()
        for k,v in (("offset",1002),("nonce","2"*32),("complete",False),
                    ("answered","2027-01-01T08:20:00Z"),("ready","2027-01-01T08:16:39Z")):
            self.ticket[k]=v
            with self.assertRaises(ValueError):
                self.verify()
            self.ticket[k]=self.finished[k]
        self.note("late")
        self.ticket.update(status="late",answered=self.finished["next_spend"])
        self.verify()
        self.note("unspent")
        self.ticket.update(status="unspent")
        del self.ticket["next_spend"]
        with self.assertRaises(ValueError):
            self.verify()
        self.row["state"]="closed"
        self.verify()

    def test_noncoverage_is_visible(self):
        self.row["state"]="closed"
        with self.assertRaisesRegex(ValueError,"Mark a missed"):
            self.verify()
        self.ticket.update(status="missed",reason="No qualifying material")
        self.verify()
        self.ticket.clear()
        self.ticket.update(status="missed",reason="External reader unavailable")
        self.verify()
        self.ticket["reason"]=" "
        with self.assertRaises(ValueError):
            self.verify()

    def test_fixed_window_and_source(self):
        for change in ({"start":self.end},{"end":"2027-01-01T11:41:00Z"},{"digest":"bad"}):
            with self.assertRaises(ValueError):
                window(self.row,{**self.ticket,**change},period.utc)
        with self.assertRaises(ValueError):
            successor({**self.old,"state":"active"},"a"*40,"new",self.first,self.end,1200,self.ticket)
        original=json.dumps(self.row)
        with patch.object(period,"git") as git:
            witness=[json.dumps(self.old),"c"*40,"a"*40,original]
            git.side_effect=witness+["1"]+witness+[str(int(self.at))]+witness
            check(self.row,"e"*40,git)
            with self.assertRaisesRegex(ValueError,"Late registration"):
                check(self.row,"e"*40,git)
            self.row["until"]="2027-01-02T12:00:00Z"
            with self.assertRaisesRegex(ValueError,"commitment changed"):
                check(self.row,"e"*40,git)
