"""An open algebraic check on spent pilot tapes. Does not run an actor."""
from collections import Counter
from itertools import combinations
import gzip
import json
from pathlib import Path

from transfer.world import Mirror


def pack(bits):
    return sum(int(x) << j for j, x in enumerate(bits))


def shifts(words):
    """Translations score once for each *distinct* word carried into the support."""
    return Counter(x ^ y for x in words for y in words if x != y)


def stabilizer(words):
    return {v for v,n in shifts(words).items() if n == len(words)}


def brief(words, actual):
    counts = shifts(words)
    top = max(counts.values())
    tied = sum(x == top for x in counts.values())
    return ("miss" if counts[actual] < top else "unique" if tied == 1 else "tie")


def paid(path):
    stamp,d = json.loads(gzip.decompress(path.read_bytes()))
    _,a,i,t,law,m = stamp
    if law != "free" or m != "context":
        raise ValueError(stamp)
    world = Mirror("reflect:open:pilot",a,i,t,law)
    f = world.field
    paid = d["tapes"][0][0]
    words = []
    theoretical = set()
    for leg in f.legs[:-1]:
        turn = int(paid[len(words)+leg.fork])
        for frame in leg.frames:
            allowed = [12+j for j in f.routing] if frame is None else [frame]
            theoretical.update(pack(world.encode(f.frames[u], b)) for u in allowed for b in (0,1))
            displayed = 12+f.routing[turn] if frame is None else frame
            words.append(pack(world.encode(f.frames[displayed], world.side[len(words)])))
    goal = 1 << world.extra
    if len(words) != len(paid) or goal not in stabilizer(theoretical):
        raise ValueError("Generator mismatch")
    return len(theoretical)//2, len(stabilizer(theoretical)), [brief(set(words[:k]),goal) for k in (64,128,None)]


if __name__ == "__main__":
    import sys
    # Counts in the product of a four-bit alphabet and one complete binary fiber.
    for f in sorted(Path(sys.argv[1]).glob("*-free-context.json.gz")):
        print(f.name,*paid(f))
    for size in (7,8,9,10,12,16):
        n = Counter(2 * len(stabilizer(set(s))) + 1 for s in combinations(range(16),size))
        print(size,dict(sorted(n.items())))
