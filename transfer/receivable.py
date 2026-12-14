"""A late return need not erase a bill that arrived early.

As soon as a departure would expire from the 64-position trail,
save the first payment for each intervening word in order, at
most 63 different words. Do not save repeated bills or anything
that happens later. Memory remains proportional to alphabet size.
"""
from transfer.agreement import Concord,comparable
from transfer.ballot import Prices
from transfer.compact import Folded,FoldedCarrier


class Escrow(Folded):
    def reset(self):
        super().reset()
        self.outstanding={}

    def record(self,key,a,x,signs):
        if len(self.trail)==self.horizon:
            old=self.trail[0][0]
            if old!=key and self.last.get(old)==self.now-self.horizon:
                first={}
                for word,pay in tuple(self.trail)[1:]:
                    first.setdefault(word,pay)
                self.outstanding[old]=tuple(first.items())
        super().record(key,a,x,signs)

    def interval(self,key):
        if key in self.outstanding:
            return self.outstanding.pop(key)
        return super().interval(key)


class LongTape(Folded):
    horizon=256


class Longer(Concord):
    guide_type=LongTape


class Invoice(Concord):
    guide_type=Escrow


class PrivateInvoice(FoldedCarrier):
    guide_type=Escrow


class CopyInvoice(Invoice):
    """With the very same training, copy others' answers when aliases conflict."""
    def resolve_order(self,key,entry,signs):
        j,quote=super().resolve_order(key,entry,signs)
        if not self.alias[3]:
            return j,quote
        votes=[t.rows[j][signs[j]] for t in self.witnesses(key) if comparable(t)&(1<<j)]
        if not votes:
            return j,quote
        prices=tuple((.5+sum(v.pay[a]-.5 for v in votes))/(1+sum(v.n[a]-1 for v in votes))
                     for a in range(self.guide.k))
        return j,prices


class Table(Prices):
    """No role pooling, two-visit forecast, or information from unchosen moves."""
    def quote(self,signs,connected,forecast):
        j=self.trial.best
        return self.trial.rows[j][signs[j]].values()


class Clerk(Invoice):
    """Use local two-receipt fallback until a price marker is earned."""
    import_order=False
    factory=Table


class PrivateClerk(PrivateInvoice):
    import_order=False
    factory=Table
