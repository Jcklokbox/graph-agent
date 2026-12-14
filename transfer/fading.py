"""What has to adapt: the reliability of a partition or the price in it?

Use the existing survival constant for one more clock. The two
experiments discount different sufficient statistics. This is not a
claim that the two explanations are mutually exclusive.
"""
from transfer.quotient import Patient
from transfer.reprice import Discounted
from transfer.sketch import Page


class Continued(Discounted):
    """Also discount the old price on a repeat with no missed opportunity."""
    def observe(self, a, reward):
        self.mass[a] *= .95
        self.credit[a] *= .95
        super().observe(a, reward)


class RecentFit:
    """Age only the fit of each candidate explanation, not its price."""
    def fade(self):
        for j in range(len(self.count)):
            self.count[j] *= .95
            self.sum[j] *= .95
        self.total *= .95
        self.fit = sum(y*y/(n+1) for y,n in zip(self.sum,self.count,strict=True))

    @property
    def passive(self):
        return self.total**2 / (1 + sum(self.count))


class Fitted(RecentFit, Discounted):
    pass


class Joint(RecentFit, Continued):
    pass


class Temporal(Page):
    def compare(self, a, reward, words, bit):
        # The two sides compete on the same calendar. Not seeing a
        # marker does not pause the evidence clock on its other side.
        self.all.fade()
        for sides in self.groups.values():
            for row in sides:
                row.fade()
        return super().compare(a, reward, words, bit)


class RecentPrices(Patient):
    row = Continued


class RecentRules(Patient):
    page = Temporal
    row = Fitted


class RecentBoth(RecentRules):
    row = Joint
