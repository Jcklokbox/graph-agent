from io import BytesIO
from unittest import TestCase
import gzip
import json
from zipfile import ZipFile

from ops.provenance import digest,matrix,need


class EvidenceTests(TestCase):
    def test_binding(self):
        plan=dict(areas=["a"],calendars=[2],tasks=["job"],laws=["law"],methods=["m"])
        lock=json.dumps(dict(sources={"z.py":"abc"},plan=plan)).encode()
        key=digest(lock)
        raw=json.dumps([[key,"a",2,"job","law","m"],{"result":1}]).encode()
        report=dict(key=key,plan=plan,cells=1,evidence=digest((json.dumps([digest(raw)])+"\n").encode()))
        def check(payload,registration):
            with ZipFile(BytesIO(),"w") as z:
                z.writestr("s/lock.json",lock)
                z.writestr("s/a-2-job-law-m.json.gz",gzip.compress(payload))
                return matrix(z,"s",registration)
        self.assertEqual(check(raw,report),{"z.py":"abc"})
        with self.assertRaisesRegex(ValueError,"changed data"):
            check(raw+b" ",report)
        with self.assertRaisesRegex(ValueError,"Wrong cell"):
            check(raw.replace(b"job",b"new"),report)
        with self.assertRaisesRegex(ValueError,"Wrong lock"):
            check(raw,dict(report,key="missing"))
        with self.assertRaisesRegex(ValueError,"incomplete"):
            need(False,"incomplete")
