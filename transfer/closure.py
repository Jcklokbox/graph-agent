"""Price a partly predicted word when every possible completion agrees.

The input tables have one address per next-bit prediction and contain
at most one row per assignment to that address. A missing row is NOT
a vote. The default requires all compatible assignments, not a sample.
"""
from transfer.dynamics import resolve,scope
from transfer.menu import Cautious


class AllRows(Cautious):
    """Use no value for an unknown input unless it cannot affect the answer."""
    strict=True

    def answer(self,j,word):
        if j not in self.notes:
            return resolve(self.edges[j],word,self.strict)
        tab,(term,ready)=self.notes[j]
        v=resolve(tab,word,self.strict)
        if v is None:
            return None
        if term&word:
            return -v if ready else None
        return v if scope(term)&word else None


class SomeRows(AllRows):
    """Weaker control: ignore unobserved entries if known ones agree."""
    strict=False
