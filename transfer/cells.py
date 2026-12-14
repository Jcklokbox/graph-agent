"""An address can factor into a common visit and a local price.

Two sorts of retention matter: sharing the definition of a trip across
a difference in appearance and sharing *estimates* across that same
difference. Keep the former, remove the latter.
"""
from transfer.facets import READING
from transfer.quotient import Patient
from transfer.reprice import Renewed
from transfer.fading import Continued


class Ledger:
    """Standalone two-way table. Update the old visit. Ask about this one."""
    def __init__(self,n,row):
        self.n, self.row = n, row
        self.all, self.windows = row(n), {}
        self.best = None
        self.advantage = 0.

    def observe(self, a, value, labels):
        self.all.observe(a, value)
        for tag in labels:
            if tag != READING and tag not in self.windows:
                self.windows[tag] = self.row(self.n), self.row(self.n)
        self.best = None
        active, passive, gain = self.all.fit, self.all.passive, 0.
        for tag,(x,y) in self.windows.items():
            (y if tag in labels else x).observe(a,value)
            fit, null = x.fit+y.fit, x.passive+y.passive
            active, passive = max(active,fit), max(passive,null)
            lead = fit-max(self.all.fit,null)
            if lead > gain+1e-12:
                gain, self.best = lead, tag
        self.advantage = active-passive

    def scores(self, labels):
        if self.best is None:
            return self.all.scores()
        return self.windows[self.best][self.best in labels].scores()


class BySide:
    """Learn a split independently on each side, without resetting a return."""
    def __init__(self,n,row):
        self.old = {}
        self.ledgers = [Ledger(n,row), Ledger(n,row)]

    def compare(self, a, reward, words, bit):
        self.ledgers[READING in self.old].observe(a,reward,self.old)
        self.old = dict.fromkeys(words)
        if bit:
            self.old[READING] = None
        self.advantage = sum(part.advantage for part in self.ledgers)
        origin = self.ledgers[bool(bit)]
        self.selected = origin.all if origin.best is None else origin.windows[origin.best][origin.best in self.old]
        return self.selected.scores()


class Separate(Patient):
    page = BySide


class SeparateFresh(Separate):
    row = Renewed


class SeparateRecent(Separate):
    row = Continued

class Mutual(BySide):
    """Both sides must agree on which event earns an account, not its price."""
    def compare(self, a, reward, words, bit):
        # Record actual price only in the departure account.
        single = super().compare(a,reward,words,bit)
        if bit is None:
            return single
        older, other = self.ledgers
        common = older.all.fit+other.all.fit
        passive = older.all.passive+other.all.passive
        active = common
        best, gain = None, 0.
        for tag,u in older.windows.items():
            v = other.windows.get(tag)
            if v is None:
                continue
            x,y,z,w = (*u,*v)
            fit = x.fit+y.fit+z.fit+w.fit
            null = x.passive+y.passive+z.passive+w.passive
            active, passive = max(active,fit), max(passive,null)
            lead = fit-max(common,null)
            if lead > gain+1e-12:
                gain, best = lead, tag
        self.advantage = active-passive
        source = self.ledgers[bool(bit)]
        self.selected = source.all if best is None else source.windows[best][best in self.old]
        return self.selected.scores()


class MutualLedger(Separate):
    page = Mutual


class MutualFresh(MutualLedger):
    row = Renewed


class MutualRecent(MutualLedger):
    row = Continued
