"""Separate credit assignment from the expectation over future markers.

All models buy one command at a time. The registered Weave and
SeparateVisits are retained unmodified in weave.py.
"""
from transfer.weave import Account, Weave


class Decomposed(Account):
    """Control the two parts of the planning equation separately."""
    future_marker="current"

    def quote(self,signs,connected,forecast):
        if self.trial.best is None or not forecast:
            return super().quote(signs,connected,forecast)
        today=super().quote(signs,connected,False)
        tables=[s.rates()[1] for s in self.slots]
        weights=[s.total-.5 for s in self.trial.rows[self.trial.best]]
        prob=[x/sum(weights) for x in weights]
        def next_visit(a):
            if self.future_marker=="current":
                return max(tables[signs[self.trial.best]][a])
            if self.future_marker=="commit":
                # Choose b conceptually BEFORE seeing the next marker.
                # No obligation to execute it: re-quote at the next visit.
                return max(sum(w*t[a][b] for w,t in zip(prob,tables,strict=True))
                           for b in range(self.n))
            if self.future_marker=="expect":
                return sum(w*max(t[a]) for w,t in zip(prob,tables,strict=True))
            raise ValueError("Unknown assumption")
        return [x+.9*next_visit(a) for a,x in enumerate(today)]


class CurrentMarker(Weave):
    """One actual predecessor, estimate next value under the current marker."""
    future_marker="current"

    def account(self,key):
        if key not in self.pages:
            page=Decomposed(self.k,len(self.pairs))
            page.future_marker=self.future_marker
            self.pages[key]=page
        return self.pages[key]


class LocalPast(CurrentMarker):
    """Independent visit chains for the past; average over future markers."""
    connected=False
    future_marker="expect"


class BeforeReading(CurrentMarker):
    """Only the lookahead forgets that a future decision can use its reading."""
    future_marker="commit"
