from unittest import TestCase

from transfer.lens import edit


class LensTest(TestCase):
    def test_missing(self):
        a=(-1,1,None)
        for op in ("keep","invert","hide"):
            self.assertIs(edit(a,2,op),a)
        self.assertEqual(edit(a,0,"invert"),(1,1,None))
        self.assertEqual(edit(a,1,"hide"),(-1,None,None))
        self.assertEqual(a,(-1,1,None))
