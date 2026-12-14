"""The development screen can discard; it must never certify a release."""

import fcntl
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from field_panel import lab, screen, watch
from field_panel.run import PANEL


class Lab(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "trial"

    def cli(self, operation, *args, code=0):
        stream = StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            try:
                status = lab.main([operation, str(self.path), *args])
            except SystemExit as exc:
                status = exc.code
        self.assertEqual(status or 0, code, stream.getvalue())
        return stream.getvalue()

    def test_replication_is_not_new_evidence(self):
        rule = "--candidate coin --target noise --guard route --pairs 1 --gain 2 --loss 1 --replicate"
        self.cli("start", "--seconds", "60", *rule.split())
        self.cli("probe", "--seconds", "30", "--profile")
        self.assertIn("first completed comparison: none", self.cli("status"))
        self.assertIn("function calls", (self.path / "job-0001/profile.txt").read_text())
        data = screen.index(screen.archive()["coin"], 1)
        files = list((self.path / "cells").glob("*.json"))
        self.assertEqual(len(files), 5)  # includes the static noise twin
        for path in files:
            row = watch.read(path)["row"]
            self.assertEqual(row, data[0, row["task"], row["branch"]])
        self.assertIn("0 new candidate lives", self.cli("probe", "--seconds", "30"))
        saved = watch.read(files[0])
        saved["row"]["rewards"] = "0" * 128
        watch.save(files[0], saved)  # checksum is valid but replay must still fail
        self.assertIn("does not replay", self.cli("probe", "--seconds", "30", code=1))

    def test_preregister_then_resume_a_real_local_factory(self):
        shutil.copytree(PANEL, self.root / "field_panel", ignore=shutil.ignore_patterns("__pycache__"))
        (self.root / "development").mkdir()

        def run(*args, expected):
            proc = subprocess.run(
                [sys.executable, "-m", "field_panel.lab", *args],
                cwd=self.root,
                timeout=30,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, expected, proc.stdout + proc.stderr)
            return proc.stdout

        rule = (
            "--candidate idea:build --against coin --target silent --guard gap --gain 100 --loss 0 --pairs 1"
        )
        run("start", "trial", "--seconds", "60", *rule.split(), expected=0)
        code = self.root / "idea.py"
        code.write_text(
            "from pathlib import Path\n"
            "from field_panel.controls import Coin\n"
            "calls = 0\n"
            "def build(seed):\n"
            "    global calls\n"
            "    calls += 1\n"
            "    if calls == 3 and not Path('once').exists():\n"
            "        Path('once').touch()\n"
            "        raise ValueError('planned interruption')\n"
            "    return Coin(seed)\n"
        )
        probe = ["probe", "trial", "--seconds", "20"]
        self.assertIn("planned interruption", run(*probe, expected=1))
        self.assertIn("first completed comparison: none", run("status", "trial", expected=0))
        self.assertIn("3 new candidate lives", run(*probe, expected=3))
        self.assertIn("DROP at +", run("status", "trial", expected=0))
        decision = watch.read(self.path / "job-0002/decision.json")
        self.assertEqual(set(decision["results"]), {"discount", "two", "coin"})
        self.assertEqual(decision["results"]["coin"]["pair"], 0)
        code.write_text(code.read_text() + "# drift\n")
        self.assertIn("do not reuse", run(*probe, expected=1))

    def test_no_reset_no_concurrent_writer_no_fake_decision(self):
        self.cli("start", "--seconds", "60")
        self.cli("start", "--seconds", "120", code=2)
        args = ["--seconds", "5", "--stage", "probe", "--", sys.executable, "-c", "raise SystemExit(124)"]
        with (self.path / "plan.json").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.cli("run", *args, code=2)
        self.cli("run", *args, code=124)
        self.assertEqual(watch.read(self.path / "job-0001/end.json")["status"], "failed")
        self.assertIn("first completed comparison: none", self.cli("status"))
        plan = self.path / "plan.json"
        plan.write_text(json.dumps({**json.loads(plan.read_text()), "seconds": 900}))
        self.assertIn("changed", self.cli("run", *args, code=2))

    def test_deadline_kills_a_stalled_group_and_keeps_output(self):
        self.cli("start", "--seconds", "1.0")
        script = (
            "import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)']);"
            "print(p.pid);time.sleep(20)"
        )
        args = ["--seconds", "10", "--stage", "stall", "--", sys.executable, "-c", script]
        self.cli("run", *args, code=124)
        job = self.path / "job-0001"
        result = watch.read(job / "end.json")
        self.assertEqual(result["status"], "timeout")
        self.assertLess(result["wall_s"], 3.0)
        self.assertLessEqual(watch.read(job / "start.json")["cap_s"], 1.0)
        pid = int((job / "log.txt").read_text())
        proc = Path(f"/proc/{pid}/stat")
        try:
            self.assertIn(proc.read_text().split()[2], ("Z", "X"))
        except FileNotFoundError:
            pass
        self.assertIn("expired", self.cli("run", *args, code=2))
        self.assertFalse((self.path / "job-0002").exists())

    def test_good_setup_can_hide_a_lost_skill(self):
        old = screen.archive()

        def focus(key):
            rows = screen.index(old[key], 12)
            return {k: v for k, v in rows.items() if k[1] in ("gap", "resource")}

        rule = {"target": "gap", "guard": "resource", "gain": 1, "loss": 1, "skill_loss": 5}
        result = screen.compare(rule, focus("renew"), focus("two"))
        self.assertGreater(result["means"]["resource/null"], 0)
        self.assertLess(result["post_hit_pp"]["resource/null"], -16)
        self.assertIn("resource/null:post-hit", result["rejected"])
        self.assertNotIn("gap/null", result["post_hit_pp"])

    def test_bad_rules_do_not_start_a_clock(self):
        self.cli("start", "--seconds", "nan", code=2)
        base = ["--seconds", "30", "--target", "silent", "--guard", "gap", "--candidate", "coin"]
        self.cli("start", *base, code=2)
        self.cli("start", *base, "--gain", "1", "--loss", "-1", code=2)
        self.cli("start", *base, "--gain", "1", "--loss", "1", "--guard", "silent", code=2)
        self.assertFalse(self.path.exists())
