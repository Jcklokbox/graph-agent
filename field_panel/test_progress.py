"""An incomplete later bundle must never displace a missing earlier one."""

import unittest

from field_panel.card import ORDER
from field_panel.progress import common_prefix


class Preview(unittest.TestCase):
    def test_matched_prefix_only(self):
        data = {k: {"blocks": {"0": [], "1": [], "2": []}} for k in ORDER}
        self.assertEqual(common_prefix(data), 3)
        del data["main"]["blocks"]["1"]
        self.assertEqual(common_prefix(data), 1)
        self.assertEqual(common_prefix({}), 0)
