from hashlib import sha256
import json
import unittest

from transfer.matched import contrast,validate


class MatchedTests(unittest.TestCase):
    def test_unequal_regions(self):
        a=[[1.,3.],[4.,4.,4.,4.]]
        b=[[0.,0.],[0.]*4]
        self.assertEqual(contrast(a,b),(3.,2.,4.))
        with self.assertRaises(ValueError):
            contrast(a,b[:1])

    def test_readback_and_corruption(self):
        p=dict(tasks=["one","two"],methods=["a","b"],areas=["one"],calendars=[1,2],laws=["l"],fields=["x"])
        raw=json.dumps(dict(plan=p,scores={"l":{"a":{"x":2},"b":{"x":4}}},
                            against_first={"l":{"b":{"x":[2,0,4]}}})).encode()
        data={"a":[[1.,3.]],"b":[[4.,4.]]}
        row=dict(summary_sha256=sha256(raw).hexdigest(),values={"x":{"l":data}})
        validate(row,raw)
        row["tasks"]={"one":{"x":{"l":dict(a=[[0.,2.]],b=[[4.,5.]])}},
                      "two":{"x":{"l":dict(a=[[2.,4.]],b=[[4.,3.]])}}}
        validate(row,raw)
        row["tasks"]["one"]["x"]["l"]["a"][0][0]=.2
        with self.assertRaises(ValueError):
            validate(row,raw)
        del row["tasks"]
        with self.assertRaises(ValueError):
            validate(row,raw+b" ")
        for broken in ([[1.,7.]],[[4.]],[[5.,5.]],[[float("nan"),4.]]):
            data["b"]=broken
            with self.assertRaises(ValueError):
                validate(row,raw)
