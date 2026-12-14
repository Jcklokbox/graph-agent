"""An equality-preserving return key under a change of binary coordinates.

Only the actor's own observed words enter this choice. No event names,
task labels, masks from the world, future observations or counterfactual
payments. A mask is a candidate for pooling visits, NOT a declaration
that the remaining information has no value.
"""
from collections import Counter
from math import comb

from transfer.reprice import Rebuild, Reprice


def pack(bits):
    return sum(int(x) << j for j, x in enumerate(bits))


def rank(words):
    """Dimension of the affine span of the observed support over GF(2)."""
    basis = {}
    a = next(iter(words))
    for w in words:
        x = w ^ a
        while x:
            k = x.bit_length() - 1
            if k not in basis:
                basis[k] = x
                break
            x ^= basis[k]
    return len(basis)


def expected_directions(width, size, matches):
    """Search fee: fixed-size random subset of a cube, not a significance test.

    One fixed translation partitions the cube into disjoint pairs. For j
    occupied pairs, also choose the singleton pairs and their orientation.
    Real trajectories are dependent; the span was estimated on the same
    history. This is a conservative coding heuristic, not a sampling law.
    """
    pairs = 1 << (width - 1)
    ways = 0
    for j in range(matches // 2, size // 2 + 1):
        singles = size - 2*j
        ways += comb(pairs,j) * comb(pairs-j,singles) * (1 << singles)
    return (2*pairs-1)*ways / comb(2*pairs,size)


def direction(batch):
    words = set(map(pack, batch))
    if len(words) < 2:
        return None
    votes = Counter(x ^ y for x in words for y in words if x != y)
    peak = max(votes.values())
    if list(votes.values()).count(peak) != 1:
        return None
    if expected_directions(rank(words), len(words), peak) > 0.1:
        return None
    return max(votes, key=votes.get)


class Orbits:
    """Group x and x XOR mask. The first example names a local orientation."""
    canonical = True

    def select(self, words):
        self.mask = direction(words)
        self.origins = {}
        if self.mask is not None:
            return (self.mask & -self.mask).bit_length() - 1
        return None

    def key(self, raw):
        if self.drop is None:
            return raw, None
        side = raw[self.drop]
        flip = self.mask if side else 0
        base = tuple(x ^ ((flip >> i) & 1) for i,x in enumerate(raw) if i != self.drop)
        if self.canonical:
            side ^= self.origins.setdefault(base, side)
        return base, side


class Fiber(Orbits, Reprice):
    """A two-slot discounted table using translated return pairs."""


class Fresh(Orbits, Rebuild):
    """As Fiber but the more expensive renewal estimate."""


class Pivot(Fiber):
    """Ablation: leave the local orientation to the lowest set coordinate."""
    canonical = False


class Patient(Fiber):
    """Retry only after abstaining. Never replace an accepted return key."""
    attempts = (64,128,256)


class PatientFresh(Fresh):
    attempts = Patient.attempts
