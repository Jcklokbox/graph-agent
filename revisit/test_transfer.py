"""Protocol checks on rehearsal schedules only."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from revisit.transfer import POPS, SCENES, H, World, shard


class Script:
    """Open-loop fixture only; the worlds do not expose action labels to any fitted policy."""

    def __init__(self, actions, game):
        self.actions = iter(actions)
        self.game = game
        self.pending = False
        self.prev = 0.5
        self.observed = []

    def step(self, x):
        if self.pending or len(x) != 4 or self.prev != x[self.game.reward]:
            raise AssertionError("Feedback contract")
        self.pending = True
        return next(self.actions)

    def learn(self, y):
        if not self.pending:
            raise AssertionError("Learn without a choice")
        self.prev = y[self.game.reward]
        self.observed.append(y)
        self.pending = False


def by_role(game, sequence):
    return Script([game.roles.index(i) for i in sequence], game)


class TransferContract(unittest.TestCase):
    def test_equal_bills_and_replay(self):
        for k in POPS:
            for index in (0, 1):
                for scene in SCENES:
                    game = World(k, index, scene, practice=True)

                    def fixture(*_, k=k, game=game):
                        return Script([i % k for i in range(H)], game)

                    trace, result = game.pair(build=fixture)
                    self.assertEqual(len(trace), 4 * H)
                    self.assertEqual((trace, result), game.pair(saved=trace))
                    paid = sum(map(int, trace[H : 2 * H] + trace[3 * H :]))
                    self.assertAlmostEqual(result["earned"], 100 * paid / (2 * game.n * H))
                    self.assertNotEqual(game.seed, World(k, index, scene, practice=True).rng)

    def test_incumbent_never_expires(self):
        for scene in SCENES:
            game = World(4, 1, scene, practice=True)
            traces = []
            for live in (False, True):
                actor = by_role(game, [0] * H)
                trace, scores = game.walk(live, actor)
                self.assertEqual(len(actor.observed), H)
                self.assertFalse(actor.pending)
                self.assertEqual(scores["new"], 0)
                self.assertEqual(scores["delay"], H - game.cut)
                traces.append(trace)
            self.assertEqual(*traces)

    def test_multistep_hidden_price(self):
        game = World(3, 0, "latch", practice=True)
        for live in (False, True):
            _, row = game.walk(live, by_role(game, [i % 2 for i in range(H)]))
            self.assertEqual(row["delay"], H - game.cut)
            self.assertAlmostEqual(row["expected"], 50 * (game.p + game.q))
        _, row = game.walk(True, by_role(game, [0] * game.cut + [1] * (H - game.cut)))
        self.assertEqual(row["delay"], 1)
        self.assertAlmostEqual(
            row["expected"], 100 * (game.p * game.cut + game.q + game.high * (H - game.cut - 1)) / H
        )

    def test_departure_is_billed_at_arrival(self):
        for scene, n in (("path", 2), ("tunnel", 3)):
            game = World(4, 1, scene, practice=True)
            first = n * ((game.cut + n - 1) // n)
            strategy = [1 if t >= first and t % n == 0 else 0 for t in range(H)]
            actor = by_role(game, strategy)
            _, row = game.walk(True, actor)
            self.assertEqual(row["delay"], first - game.cut)
            self.assertEqual(row["new"], 100.0)
            self.assertEqual(row["acquire"], 100.0)
            rate = (game.p * first / n + game.high * (H - first) / n + 0.5 * (H - H / n)) / H
            self.assertAlmostEqual(row["expected"], 100 * rate)
            obs = actor.observed[first + n - 2]
            self.assertEqual(obs[: game.reward] + obs[game.reward + 1 :], game.frames[5])

    def test_ring_means_destination(self):
        game = World(3, 1, "ring", practice=True)
        strategy = [int(t == game.cut) for t in range(H)]
        _, row = game.walk(True, by_role(game, strategy))
        self.assertEqual(row["delay"], 0)
        self.assertEqual(row["new"], 100.0)
        self.assertAlmostEqual(row["expected"], 100 * (game.p * game.cut + game.high * (H - game.cut)) / H)

    def test_earlier_cue_is_required(self):
        game = World(4, 1, "echo", practice=True)
        strategy = [game.draws[t - 2] & 1 if t % 3 == 2 else 0 for t in range(H)]
        _, row = game.walk(True, by_role(game, strategy))
        self.assertEqual(row["old"], 100.0)
        self.assertEqual(row["new"], 0.0)
        self.assertAlmostEqual(row["expected"], 100 * (game.p + 1.0) / 3)

    def test_checkpoint_mode_and_checksum(self):
        with TemporaryDirectory() as root:
            key = ("local", 3, 0)
            folder = Path(root)
            a = shard(key, folder=folder, practice=True, create=True)
            b = shard(key, folder=folder, practice=True, create=True)
            self.assertEqual(a[:2], b[:2])
            self.assertTrue(a[2])
            self.assertFalse(b[2])
            with self.assertRaises(ValueError):
                shard(key, folder=folder, practice=False)
            path = next(folder.glob("*.json"))
            data = json.loads(path.read_bytes())
            data["pairs"]["echo"] = "0" * (4 * H)
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                shard(key, folder=folder, practice=True)


if __name__ == "__main__":
    unittest.main()
