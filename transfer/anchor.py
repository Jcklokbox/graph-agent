"""What does 'since last time' mean on the very first visit?

Two generic conventions for a race in which neither event has yet
occurred. The current address is available at decision time; no label
identifies a query. Keep invitation and tie streams fixed.
"""
from transfer.notation import RewriteRace


class AnchorRace(RewriteRace):
    """A prior visit starts at the boundary, an unseen other event does not.

    When asking whether another event followed our previous visit
    to the CURRENT address class, never having seen either means no.
    Seen-vs-seen, seen-vs-unseen and ties between two OTHER events
    retain the previous convention. In particular this is a targeted
    intervention, not a general implementation of a partial order.
    """
    def read(self,key):
        page,signs = super().read(key)
        if key not in self.last:
            for i,(u,v) in enumerate(self.pairs):
                if key in u and not any(w in self.last for w in u+v):
                    signs[i] = True
        return page,signs


class GroundRace(RewriteRace):
    """Withhold prefix fitting until every comparison has an operand.

    The vocabulary is formed from the first 128 actual steps. While
    reindexing, skip all unresolved early records, keeping clocks and
    full charges. An accepted contrast and its alternatives are then
    assessed on the same grounded support. This costs usable examples.
    """
    def record(self,key,page,signs,a,pay):
        if all(any(w in self.last for w in u+v) for u,v in self.pairs):
            return super().record(key,page,signs,a,pay)
        self.last[key] = self.tick
        self.tick += 1
