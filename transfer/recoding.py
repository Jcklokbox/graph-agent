"""Randomized observation codes for the evaluator only."""
from random import Random


def pack(seq):
    return sum(int(x) << k for k,x in enumerate(seq))


def unpack(n, width):
    return tuple((n >> j) & 1 for j in range(width))


def code(name, width, extra, seed):
    """Return a lookup table and, if it exists, the hidden direction."""
    rng = Random(seed)
    size = 1 << width
    if name == "axis":
        return None, 1 << extra
    if name == "woven":
        # Independent columns form a bijection. Reject a one-bit image
        # of the extra reading: deleting a single wire must not solve it.
        columns, span = [], {0}
        while len(columns) < width:
            x = rng.randrange(1,size)
            if x in span or (len(columns) == extra and x.bit_count() < 2):
                continue
            columns.append(x)
            span.update([y ^ x for y in span])

        def image(i):
            word = 0
            for j,col in enumerate(columns):
                if i & (1 << j):
                    word ^= col
            return word

        return tuple(unpack(image(i),width) for i in range(size)), columns[extra]
    if name == "twist":
        while True:
            table = rng.sample(range(size),size)
            # Negative control: no common displacement of all true pairs.
            if len({x ^ table[j ^ (1 << extra)] for j,x in enumerate(table)}) > 1:
                return tuple(unpack(x,width) for x in table), None
    raise ValueError(f"No such code: {name}")
