"""No real authorization, paid history, or external service."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from field_panel import watch
from ops.receipt import bill


class AttachTests(TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder=Path(temp.name)
        self.job=job=folder/"job-0001"
        job.mkdir()
        self.args=(folder,"demo","d"*40,sha256(b"demo").hexdigest(),100,12)
        _,name,source,digest,steps,cells=self.args
        watch.save(folder/"plan.json",{"test":True})
        watch.save(job/"start.json",dict(command=["secret-local-path","-B","-m","transfer.study",name,"checked"],
                   stage="demo-checked@"+source,cap_s=30,plan=watch.digest(watch.read(folder/"plan.json"))))
        watch.save(job/"end.json",dict(status="ok",code=0,cpu_s=9,wall_s=4))
        a=dict(study=name,mode="make",revision=source,summary_sha256=digest,repriced_steps=steps,
               generated_steps=steps,made=cells,repeated=0,elapsed_s=2,probe_cpu_s=0)
        b=dict(a,mode="sample",generated_steps=10,repeated=2,made=0,elapsed_s=1)
        c=dict(a,mode="checked",generated_steps=110,repeated=2,elapsed_s=3,phases=[a,b],repricing_passes=2)
        self.logs=[a,b,c]
        self.write()

    def write(self):
        (self.job/"log.txt").write_text("\n".join(map(json.dumps,self.logs))+"\n")

    def test_happy_and_changed_phases(self):
        r=bill(*self.args)
        self.assertEqual((r["watch_wall_s"],r["made"],r["repeated"]),(4,12,2))
        self.assertNotIn("secret-local-path",json.dumps(r))
        self.logs[0]["made"]-=1
        self.write()
        with self.assertRaisesRegex(ValueError,"fresh complete"):
            bill(*self.args)

    def test_stale_source_and_duplicate(self):
        args=list(self.args)
        args[2]="b"*40
        with self.assertRaisesRegex(ValueError,"matching checked"):
            bill(*args)
        other=self.job.with_name("job-0002")
        other.mkdir()
        (other/"start.json").write_bytes((self.job/"start.json").read_bytes())
        with self.assertRaisesRegex(ValueError,"separate cost"):
            bill(*self.args)

    def test_broken_or_inconsistent_log(self):
        changed=self.logs[1].copy()
        changed["summary_sha256"]="a"*64
        self.logs[1]=changed
        self.write()
        with self.assertRaisesRegex(ValueError,"Phase records"):
            bill(*self.args)
        self.logs.pop()
        self.write()
        with self.assertRaisesRegex(ValueError,"Missing phase"):
            bill(*self.args)
