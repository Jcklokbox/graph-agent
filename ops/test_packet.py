from pathlib import Path
import json
import subprocess
import tempfile
from unittest import TestCase
from unittest.mock import patch
from ops import packet


class Pinned(TestCase):
    def test_scope(self):
        self.assertEqual(packet.check("ops/period.json",b"{}"),"{}")
        self.assertEqual(packet.check("ops/packet.py",Path(packet.__file__).read_bytes())[:3],'"""')
        for p in ("ops/recovery.json","development/graph_agent/agent.py","transfer/private.py","transfer/../x.py",
                  "transfer/data/a.json","transfer/a.zip","transfer/results/a.gz"):
            with self.assertRaises(ValueError):
                packet.check(p,b"{}")
        for raw in (b"1"*130,b"lib"+b"file_x",b"/ho"+b"me/example",b"\xff",b"x\0y",b""):
            with self.assertRaises(ValueError):
                packet.check("transfer/a.py",raw)

    def test_immutable(self):
        with tempfile.TemporaryDirectory() as d,patch.object(packet,"ROOT",Path(d)):
            root=Path(d)
            git=packet.git
            git("init","-q","-b","research/transfer")
            git("-c","user.name=Test","-c","user.email=test@example.invalid",
                "commit","--allow-empty","-q","-m","base")
            parent=git("rev-parse","HEAD").decode().strip()
            (root/"transfer").mkdir()
            paths=["transfer/README.md","transfer/work.py"]
            for p in paths:
                (root/p).write_text("test ≠ proof\n")
                git("add","--",p)
            tree=git("write-tree").decode().strip()
            report=json.loads(packet.encode(parent,tree,paths))
            content=json.loads(packet.encode(parent,tree,paths,True))
            self.assertEqual([r["path"] for r in report["files"]],paths)
            self.assertTrue(all(x["content"]=="test ≠ proof\n" for x in content))
            for a,b,c in (("a"*40,tree,paths),(parent,tree,paths[:1]),(parent,tree,paths+paths)):
                with self.assertRaises(ValueError):
                    packet.encode(a,b,c,True)
            (root/paths[0]).write_text("another\n")
            with self.assertRaises(subprocess.SubprocessError):
                packet.encode(parent,tree,paths,True)
            git("add","--",paths[0])
            with self.assertRaises(subprocess.SubprocessError):
                packet.encode(parent,tree,paths,True)
