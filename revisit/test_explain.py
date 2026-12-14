"""Sanity checks on traces before inspecting any held-out examples."""

from dataclasses import replace
from unittest import TestCase

from revisit.contest_actors import build
from revisit.explain import first, inspect, tariff
from revisit.lives import play, tape
from revisit.scoring import pack, score


class Trace(TestCase):
    def paired(self, family):
        g = tape("practice", 0, family)
        create = build("candidate")
        data = pack(play(g, create, False) + play(g, create, True))
        trace = inspect(g, data, create)
        return g, data, trace

    def test_tariff(self):
        g, receipt, trace = self.paired("tariff")
        result = tariff(g, trace)
        self.assertAlmostEqual(result["cheap"] - result["dear"], score(g, receipt)["selection"])
        self.assertGreaterEqual(result["cheap"], result["cheap_induced"])

    def test_known_inferior_before_payoff(self):
        g, _, trace = self.paired("plain")
        # Synthetic, non-physical record to check classification only:
        # one success on 3 inferior probes and 3/3 on the incumbent.
        choose = str(1 - g.offers[0].main)
        stay = str(g.offers[0].main)
        actions = choose * 3 + stay * 3 + choose
        d = replace(
            trace[0][0],
            action=int(choose),
            forecast=(0.5, 0.5),
            on_return=(0, 0),
            via_motion=(0, 0),
            without_age=(0, 0),
            revisit=(float(choose == "0"), float(choose == "1")),
        )
        # A tie in the absence of age does not count as a reversal.
        scripted = replace(g, cut=6)
        event, _ = first(scripted, ([d] * 7, actions, "1001111"))
        self.assertTrue(event["known"])
        self.assertFalse(event["clock"])
        d = replace(d, forecast=tuple(0.25 if j == d.action else 0.75 for j in range(2)))
        for r in "01":
            event, example = first(scripted, ([d] * 7, actions, "100111" + r))
            self.assertTrue(event["strict"])
            self.assertEqual(example["paid"], int(r))
        event, _ = first(scripted, ([d] * 7, actions, "1001101"))
        self.assertFalse(event["strict"])
        event, example = first(scripted, ([d] * 7, actions[:-1] + stay, "1001101"))
        self.assertFalse(event["tested"])
        self.assertIsNone(example)
