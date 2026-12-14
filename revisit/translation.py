"""Run the optional package policy from scratch and verify the frozen binary ledger."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from graph_agent.revisit import RevisitAgent

from revisit.lives import play, tape
from revisit.probe import records
from revisit.scoring import pack
from revisit.track import canonical, lock


def build(seed):
    return RevisitAgent(4, 2, 3, seed)


def reproduce(pair):
    key, raw = pair
    game = tape(*key)
    observed = pack(play(game, build, False) + play(game, build, True))
    if raw != observed:
        raise ValueError(f"Product does not reproduce paid choices at {key}")
    return 2 * len(game.offers), f"{key}:{observed}".encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 10))
    args = parser.parse_args()
    import graph_agent.revisit

    receipt = {
        "protocol": lock(),
        "product": sha256(Path(graph_agent.revisit.__file__).read_bytes()).hexdigest(),
        "pairs": 0,
        "choices_and_rewards": 0,
    }
    digest = sha256()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for count, pair in pool.map(reproduce, records(args.folder, "revisit"), chunksize=2):
            receipt["pairs"] += 1
            receipt["choices_and_rewards"] += count
            digest.update(pair)
    receipt["ledger"] = digest.hexdigest()
    print(canonical(receipt).decode())


if __name__ == "__main__":
    main()
