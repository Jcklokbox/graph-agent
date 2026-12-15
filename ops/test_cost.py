import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from ops.cost import summarize


class CostTest(TestCase):
    def test_distinct_costs(self):
        tag="trial@"+"a"*40
        case=dict(stage=tag,status="ok",study="x",cpu=2.,wall=1.)
        lost=dict(stage=tag,status="interrupted")
        other=dict(stage=tag,status="failed",cpu=1.,wall=.9)
        rows=[lost,case,other]
        index=dict(period="unit",settled=dict(number=3),charges=rows)
        with TemporaryDirectory() as path:
            root=Path(path)
            summary=b'{"steps":6,"cells":3}'
            report=root/"x.json"
            report.write_bytes(summary)
            row=dict(study="x",summary_sha256=sha256(summary).hexdigest(),
                     stage=tag,revision="a"*40,watch_wall_s=1.,watch_cpu_s=2.,
                     generated_steps=8,mode="checked",repeated=1,
                     phases=[dict(mode="sample",elapsed_s=.1)])
            (root/"x-cost.json").write_text(json.dumps([row]))
            cost=summarize(index,root)
            self.assertEqual((cost["unknown"],cost["failed"]),([1],[3]))
            self.assertEqual((cost["wall"],cost["cpu"],cost["sample"]),(1.9,3.,.1))
            self.assertEqual((cost["generated_steps"],cost["steps"]),(8,6))
            for bad in (dict(lost,wall=0),dict(case,cpu=True),dict(case,cpu=7.0),case):
                with self.assertRaises(ValueError):
                    summarize(dict(index,charges=[bad,case,other]),root)
            report.write_bytes(summary+b" ")
            with self.assertRaises(ValueError):
                summarize(index,root)
