"""Whose *question*, as distinct from whose answer, is reusable?

If two order markers have not once disagreed on any local purchase,
they can still disagree now. Use the questions that also survived at
other departures. Never pool their commands, money or orientation.
"""
from transfer.compact import FoldedCarrier,FoldedBearer


def indices(mask):
    while mask:
        bit=mask & -mask
        yield bit.bit_length()-1
        mask^=bit


def strength(trial,j):
    u,v=trial.rows[j]
    gain=u.active+v.active-max(trial.pooled.active,u.passive+v.passive)
    return max(0.,gain-trial.fee)


def comparable(trial):
    if trial.best is None:
        return 0
    return trial.equivalent(trial.best)


def side(trial,j,k,sign):
    """Convert a live bit into the orientation of the stored comparison."""
    flip=((trial.polarity>>j)^(trial.polarity>>k))&1
    return bool(sign)^bool(flip)


class Recurrence:
    def witnesses(self,key):
        for loc,page in self.guide.pages.items():
            if loc!=key:
                trial=page.ledger[page.origin].trial
                if trial.best is not None:
                    yield trial

    def support(self,j,trials):
        return sum(bool(comparable(t)&(1<<j)) for t in trials)

    def resolve_order(self,key,entry,signs):
        q=entry.trial
        j=q.best
        candidates=tuple(indices(comparable(q)))
        # Stored proposals learn the *actual* bits; alter only the
        # current quote. The previous order cannot be inferred retroactively.
        aliases=[k for k in candidates if side(q,j,k,signs[k])!=signs[j]]
        if not aliases:
            self.alias=(j,j,len(candidates),0,0)
            return super().resolve_order(key,entry,signs)
        votes=tuple(self.witnesses(key))
        scores={k:self.support(k,votes) for k in candidates}
        winner=max(candidates,key=scores.get)
        self.alias=(j,winner,len(candidates),len(aliases),scores[winner])
        bits=signs.copy()
        bits[j]=side(q,j,winner,signs[winner])
        return winner,tuple(entry.quote(bits,True,True))


class Concord(Recurrence,FoldedCarrier):
    pass


class Parallel(Recurrence,FoldedBearer):
    pass


class Totals(Concord):
    """Use every positive price-likelihood gain; no winning-class count."""
    def support(self,j,trials):
        return sum(strength(t,j) for t in trials)
