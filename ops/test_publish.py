from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from ops import period


class Adopt(TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        local=Path(d.name)/"work"
        remote=Path(d.name)/"source"
        self.branch="research/proof"
        self.local=local
        self.remote=remote
        def git(directory,*args):
            return subprocess.check_output(["git","-C",directory,"-c","user.name=Fixture",
                "-c","user.email=fixture@example.invalid","-c","commit.gpgsign=false",*args]).decode().strip()
        self.git=git
        remote.mkdir()
        git(remote,"init","-q","-b",self.branch)
        self.parent=self.advance("parent")
        git(d.name,"clone","-q",str(remote),str(local))
        self.child=self.advance("change")
        self.stage("change")
        for key,value in (("ROOT",local),("UPSTREAM",str(remote))):
            switch=patch.object(period,key,value)
            switch.start()
            self.addCleanup(switch.stop)

    def advance(self,body):
        (self.remote/"a").write_text(body)
        self.git(self.remote,"add","a")
        self.git(self.remote,"commit","-qm","Example")
        return self.git(self.remote,"rev-parse","HEAD")

    def stage(self,body):
        (self.local/"a").write_text(body)
        self.git(self.local,"add","a")

    def follow(self):
        return period.follow_publication(self.branch,self.parent,self.child)

    def test_single_publication(self):
        self.assertEqual(self.follow(),self.child)
        self.assertFalse(period.git("status","--porcelain"))
        with self.assertRaisesRegex(ValueError,"Local branch"):
            self.follow()
        self.assertEqual(period.git("rev-parse","HEAD"),self.child)

    def test_changed_remote_and_skipped_commit(self):
        newest=self.advance("another")
        with self.assertRaisesRegex(ValueError,"Remote tip"):
            self.follow()
        self.child=newest
        self.stage("another")
        with self.assertRaisesRegex(ValueError,"direct child"):
            self.follow()
        self.assertEqual(period.git("rev-parse","HEAD"),self.parent)

    def test_keep_mismatched_and_uncommitted_work(self):
        self.stage("different")
        with self.assertRaisesRegex(ValueError,"staged tree"):
            self.follow()
        self.stage("change")
        (self.local/"a").write_text("other")
        with self.assertRaisesRegex(ValueError,"Unstaged"):
            self.follow()
        self.assertEqual((self.local/"a").read_text(),"other")
        self.assertEqual(period.git("rev-parse","HEAD"),self.parent)
        self.assertEqual(self.git(self.remote,"rev-parse","HEAD"),self.child)
