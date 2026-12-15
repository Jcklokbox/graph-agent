"""Contract checks use synthetic clocks and local fixtures only."""
from hashlib import sha256
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

from field_panel import watch
from ops import period, resample


class Rehearsal(TestCase):
    def setUp(self):
        self.p = dict(id="line", start="2026-12-14T16:00:00Z", until="2026-12-15T05:30:00Z",
                      reserve_seconds=1800, save_seconds=2100, exposure="open-only",
                      state="active", record="record.md", branch="research/sample",
                      anchor="1"*40, product="2"*40, blocks=["A"], review={"A":{"digest":"1"*64,"status":"open", "start":"2026-12-14T18:00:00Z"}})
        self.now = period.utc("2026-12-14T21:00:00Z")

    def test_deadline_is_external_and_fixed(self):
        self.assertEqual(period.budget(self.p, self.p["until"], self.now), 28800)
        with self.assertRaises(ValueError):
            period.budget(self.p, "2026-12-15T06:30:00Z", self.now)
        for t in (self.now-86400, self.now+28800, self.now+86400):
            with self.assertRaises(ValueError):
                period.budget(self.p, self.p["until"], t)
        with self.assertRaises(ValueError):
            period.utc("2026-12-15T05:30:00")
        for value in (True, float("nan"), 0, -1):
            with self.assertRaises(ValueError):
                period.budget({**self.p, "reserve_seconds":value}, self.p["until"], self.now)

    def test_reserve_allows_reconciliation_but_not_new_work(self):
        end = period.utc(self.p["until"])
        for now in (end-self.p["reserve_seconds"], end-1):
            self.assertEqual(period.time_left(self.p, self.p["until"], now), end-now)
            with self.assertRaisesRegex(ValueError, "reserve"):
                period.budget(self.p, self.p["until"], now)
        with self.assertRaisesRegex(ValueError, "expired"):
            period.time_left(self.p, self.p["until"], end)
        with self.assertRaises(ValueError):
            period.time_left(self.p, "2026-12-15T05:31:00Z", end-1)

    def test_missing_exposure_or_closed_record(self):
        for k, v in (("exposure", None), ("exposure", "unknown"), ("state", "closed")):
            with self.assertRaises(ValueError):
                period.budget({**self.p, k:v}, self.p["until"], self.now)
        del self.p["exposure"]
        with self.assertRaises(KeyError):
            period.budget(self.p, self.p["until"], self.now)

    def test_not_early_by_declaration(self):
        nonce = "1" * 32
        digest = sha256(f"ga-20261214-v1/A/5/20/3/{nonce}".encode("ascii")).hexdigest()
        row = dict(status="late", complete=True, slot=3, nonce=nonce, digest=digest, ready="2026-12-14T18:00:00Z",
                   answered="2026-12-14T18:11:00Z", next_spend="2026-12-14T18:10:00Z")
        period.check_draw("A", row)
        for k, v in (("status","early"), ("slot", 2), ("nonce", "2"*32)):
            with self.assertRaises(ValueError):
                period.check_draw("A", {**row, k:v})
        self.assertEqual(period.outcome({**row, "answered":row["next_spend"]}), "late")

        self.assertEqual(period.outcome({**row,"complete":False}), "incomplete")
        self.assertEqual(period.outcome({**row,"answered":"2026-12-14T18:12:01Z"}), "over-budget")

    def test_counterfeit_ticket_and_missing_entry(self):
        import json
        self.p["review_anchor"] = "b"*40
        with patch.object(period,"git") as git:
            git.side_effect=["b"*40,json.dumps(self.p),"b"*40,json.dumps(self.p)]
            period.check_commitments(self.p,"a"*40)
            self.p["review"]["A"]["digest"] = "f"*64
            with self.assertRaisesRegex(ValueError, "commitments changed"):
                period.check_commitments(self.p,"a"*40)
        nonce="2"*32
        digest = sha256(f"ga-20261214-v1/A/5/20/3/{nonce}".encode("ascii")).hexdigest()
        self.p["review"]["A"].update(digest=digest, slot=3, nonce=nonce, ready="2026-12-14T18:41:00Z",
                    answered="2026-12-14T18:46:00Z", next_spend="2026-12-14T18:51:00Z", status="early", complete=True)
        with tempfile.TemporaryDirectory() as d, patch.object(period, "ROOT", Path(d)):
            record=Path(d)/"record.md"
            record.write_text("the other article")
            with self.assertRaisesRegex(ValueError, "matching review"):
                period.validate_reviews(self.p, self.now)
            record.write_text("### Review A · early\nDescription goes here.\n")
            period.validate_reviews(self.p, self.now)

    def test_stale_local_head_and_broken_pointer(self):
        with tempfile.TemporaryDirectory() as d, patch.object(period,"ROOT",Path(d)), patch.object(period,"git") as git:
            (Path(d)/"STATE.md").write_text("[Period](ops/period.json) [State](record.md)")
            (Path(d)/"record.md").touch()
            git.side_effect=["a"*40, self.p["branch"], "b"*40+"\trefs/heads/"+self.p["branch"]]
            with self.assertRaisesRegex(ValueError, "Stale"):
                period.inspect(self.p, True)
            (Path(d)/"STATE.md").write_text("old")
            with self.assertRaisesRegex(ValueError, "pointer"):
                period.inspect(self.p, False)

    def test_atomic_receipt_damage(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"out.json"
            watch.save(f, {"bills":[1,2,3]})
            f.write_bytes(f.read_bytes().replace(b"2,",b"4,"))
            with self.assertRaises(ValueError):
                watch.read(f)
            f.write_bytes(f.read_bytes()[:8])
            with self.assertRaises(ValueError):
                watch.read(f)

    def test_attempt_holes_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/"clock"
            watch.begin(folder, 120, None)
            job = folder/"job-0001"
            job.mkdir()
            watch.save(job/"start.json", {"start_s":0.0, "plan":watch.digest(watch.read(folder/"plan.json"))})
            with self.assertRaises(FileNotFoundError):
                period.check_attempts(folder)
            (job/"end.json").touch()
            with self.assertRaises(ValueError):
                period.check_attempts(folder)
            watch.save(job/"end.json", {"status":"ok","code":0,"wall_s":1.0,"end_s":1.0})
            tip = period.check_attempts(folder)
            self.assertEqual(tip["number"],1)
            period.check_attempts(folder, tip)
            job.rename(folder/"job-0002")
            with self.assertRaisesRegex(ValueError, "Missing"):
                period.check_attempts(folder)
            (folder/"job-0002").rename(folder/"lost")
            with self.assertRaisesRegex(ValueError, "saved receipt"):
                period.check_attempts(folder, tip)
            # If it was never saved, only an external witness can know.
            self.assertEqual(period.check_attempts(folder), period.ZERO)

    def test_missing_machine_needs_explicit_reconciliation(self):
        with tempfile.TemporaryDirectory() as d, patch.object(period,"time",return_value=self.now):
            folder=Path(d)/"new-clock"
            self.p["settled"]={"number":8,"sha":"b"*64}
            for previous in (None, 0, 7):
                with self.assertRaisesRegex(ValueError, "reconcile externally"):
                    period.resume(folder,self.p,self.p["until"],previous)
            self.assertEqual(period.resume(folder,self.p,self.p["until"],8), self.p["settled"])
            self.assertEqual(period.resume(folder,self.p,self.p["until"],None), self.p["settled"])
            with self.assertRaisesRegex(ValueError, "reinitialize"):
                period.resume(folder,self.p,self.p["until"],8)

    def test_missing_review_and_spurious_miss(self):
        with self.assertRaises(ValueError):
            period.validate_reviews({**self.p, "review":{}}, self.now)
        with self.assertRaises(ValueError):
            period.check_draw("A", {"digest":"f"*64, "status":"missed"})

    def test_equal_coverage(self):
        modes = [("a", "s")]*4 + [(r, m) for r in "bc" for m in "ssdd"]
        support = set()
        for seed in range(500):
            choices = resample.choose(modes, seed)
            self.assertEqual({modes[i][0] for i in choices}, set("abc"))
            self.assertNotEqual(modes[choices[1]][1], modes[choices[2]][1])
            support.update(choices)
        self.assertEqual(support, set(range(len(modes))))
        with self.assertRaises(ValueError):
            resample.choose(modes[:-1], 0)
        with self.assertRaises(ValueError):
            resample.choose(modes[1:], 0)

    def test_real_clock_interruption_requires_a_free_lock_and_specific_witness(self):
        import fcntl
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)/"clock"
            watch.begin(folder,120,None)
            job = folder/"job-0001"
            job.mkdir()
            start = dict(start_s=0.0,plan=watch.digest(watch.read(folder/"plan.json")))
            watch.save(job/"start.json",start)
            key = watch.digest(start)
            def close(request=key,witness="a"*64,prefix=period.ZERO):
                period.reconcile(folder,prefix,request,witness)

            with (folder/"plan.json").open() as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                with self.assertRaises(BlockingIOError):
                    close()
            with patch.object(watch,"boot",return_value="different"):
                with self.assertRaises(ValueError):
                    close()
            for kwargs in (dict(request="b"*64),dict(witness=""),dict(prefix={"number":9,"sha":"b"*64})):
                with self.assertRaises(ValueError):
                    close(**kwargs)
            self.assertFalse((job/"lost.json").exists())
            close()
            self.assertFalse((job/"end.json").exists())
            self.assertEqual(period.check_attempts(folder)["number"],1)
            with self.assertRaises(ValueError):
                close()
            watch.save(job/"end.json",dict(status="ok",code=0,end_s=1.,wall_s=1.))
            with self.assertRaisesRegex(ValueError,"conflicting"):
                period.check_attempts(folder)

    def test_concise_and_unknown_status(self):
        from contextlib import redirect_stdout
        from io import StringIO
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"clock"
            watch.begin(p,120,None)
            plan = watch.digest(watch.read(p/"plan.json"))
            for i in range(20):
                job = p/f"job-{i+1:04d}"
                job.mkdir()
                watch.save(job/"start.json",dict(start_s=i,plan=plan,stage=f"example-{i}"))
                with self.assertRaisesRegex(ValueError,"do not start a duplicate"):
                    period.summary(p,period.ZERO)
                watch.save(job/"end.json",dict(status="ok",code=0,wall_s=1.,cpu_s=2.,end_s=i+1.))
            s = StringIO()
            with redirect_stdout(s):
                tip=period.summary(p,period.ZERO)
            self.assertEqual(tip,period.check_attempts(p))
            self.assertLessEqual(len(s.getvalue().splitlines()),4)
            self.assertIn("40.00s child CPU",s.getvalue())
            self.assertNotIn("example-0",s.getvalue())
            s = StringIO()
            with redirect_stdout(s):
                period.summary(p,tip,True)
            self.assertIn("example-0",s.getvalue())
            self.assertIn("example-19",s.getvalue())
