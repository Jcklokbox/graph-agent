"""Factor the value update from choice of payment timing in Sketch."""
from math import sqrt

from graph_agent._bills import RenewingRow
from transfer.sketch import Row, Sketch


class Discounted(Row):
    """Same grouping measure as before. Discount only a dormant price.

    On actual reuse, reduce the influence of the old observations by
    their existing survival weight. This does not invent a payment or
    make an already successful arm arbitrarily forget.
    """
    def __init__(self, n):
        super().__init__(n)
        self.mass = [0.] * n
        self.credit = [0.] * n

    def observe(self, a, reward):
        keep = .95 ** (self.t - self.last[a])
        self.mass[a] = keep * self.mass[a] + 1
        self.credit[a] = keep * self.credit[a] + reward - .5
        super().observe(a, reward)

    def scores(self):
        return tuple(.95 ** (self.t-l) * w / (m+1) + .04 * sqrt(self.t-l)
                     for l,w,m in zip(self.last,self.credit,self.mass,strict=True))


class Renewed(Row):
    """Control: use the older value-renewal estimate but not its network."""
    def __init__(self, n):
        super().__init__(n)
        self.price = RenewingRow(n)

    def observe(self, a, reward):
        self.price.visit(a, reward, .95)
        super().observe(a, reward)

    def scores(self):
        return tuple(self.price.rate(j) - .5 + .04 * sqrt(gap)
                     for j,gap in enumerate(self.price.missed))


class Discount(Sketch):
    row = Discounted


class Renew(Sketch):
    row = Renewed


class Align(Sketch):
    """Compare the immediate bill with a later conspicuous receipt.

    Use the best active description minus the best passive description
    of the *same* slot. Both slots must be present on every return;
    if the action returns at once the slots coincide. No landmark name,
    sign or information about the length of the delay is supplied.
    """
    slots = 2

    def prices(self, path):
        return path[0][2], self.price(path[1:] or path)


class Reprice(Align):
    row = Discounted


class Rebuild(Align):
    row = Renewed
