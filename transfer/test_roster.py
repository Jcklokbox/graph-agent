"""A historical short name must not reroute an existing replay."""
from unittest import TestCase
from ast import Call, Attribute, ImportFrom, Name, parse
from pathlib import Path

from transfer import study
from transfer.quotes import Clerk
from transfer.receivable import Clerk as ReceiptClerk


class RosterTest(TestCase):
    def test_local_name(self):
        self.assertIs(study.roster("receipt")["clerk"],ReceiptClerk)
        for name,plan in study.PLANS.items():
            methods=study.roster(name)
            if "clerk" in plan["methods"] and name!="receipt":
                self.assertIs(methods["clerk"],Clerk,name)
            missing=set(plan["methods"])-methods.keys()-{"books","two","main"}
            self.assertFalse(missing,(name,missing))

    def test_declarations_are_unique(self):
        tree=parse(Path(study.__file__).read_text())
        imports=set()
        names={"context","single","book","shape",*study.BASELINES}
        for item in tree.body:
            if isinstance(item,ImportFrom):
                for alias in item.names:
                    key=alias.asname or alias.name
                    self.assertNotIn(key,imports)
                    imports.add(key)
            call=getattr(item,"value",None)
            if not (isinstance(call,Call) and isinstance(call.func,Attribute)
                    and isinstance(call.func.value,Name) and call.func.value.id=="METHODS"
                    and call.func.attr=="update"):
                continue
            for pair in call.keywords:
                self.assertIsNotNone(pair.arg)
                self.assertNotIn(pair.arg,names)
                names.add(pair.arg)
        self.assertEqual(names,study.METHODS.keys())
