import unittest
from itertools import product

from revisit.bottleneck import choices, ledger
from revisit.lives import Offer, Tape
from revisit.scoring import pack, score


class LossTest(unittest.TestCase):
    def test_controlled_history_matches_complete_enumeration(self):
        action = Offer((0, 0, 0), 0, 0.9, 0.24, 0.9, 0.3)
        idle = Offer((0, 0, 1))
        game = Tape(0, 4, (action, action, idle, action, action, action, idle, action), ((0.5, 0.5),) * 8)

        def value(path, changed):
            total = 0.0
            previous = None
            for t, (offer, a) in enumerate(zip(game.offers, path, strict=True)):
                if offer is idle:
                    total += 0.5
                else:
                    if a:
                        total += 0.24
                    elif previous == 0 and not (changed and t >= 4):
                        total += 0.3
                    else:
                        total += 0.9
                    previous = a
            return total

        for changed in (False, True):
            oracle = max(value(seq, changed) for seq in product((0, 1), repeat=8))
            self.assertAlmostEqual(max(choices(game, changed)[0][None]), oracle)
        pair = pack(("00000000", "10000000", "00000000", "10001101"))
        score(game, pair)
        for changed in (False, True):
            row = ledger(game, pair, changed)
            self.assertAlmostEqual(row["expected"], 12.5 * value([0] * 8, changed))

    def test_ambiguous_is_not_a_free_confirmation(self):
        offer = Offer((0, 0, 0), 0, 0.6, 0.1, 0.8)
        coins = [(0.8, 0.8)] * 8
        coins[3] = (0.8, 0.02)  # same win in both branches
        coins[5] = (0.8, 0.42)  # first different feedback
        game = Tape(0, 2, (offer,) * 8, tuple(coins))
        pair = pack(("00010100", "00010000", "00010100", "00010100"))
        score(game, pair)
        row = ledger(game, pair, True)
        self.assertAlmostEqual(row["wait"], 2.5)
        self.assertAlmostEqual(row["ambiguous"], 2.5)
        self.assertAlmostEqual(row["after"], 5.0)
        self.assertAlmostEqual(ledger(game, pair, False)["stable"], 12.5)


if __name__ == "__main__":
    unittest.main()
