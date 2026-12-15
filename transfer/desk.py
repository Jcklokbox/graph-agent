"""Is fast search enough, and does a cash-only table transfer as well?"""
from transfer.freight import Recurrent
from transfer.postal import Postal
from transfer.reserve import Reserve
from transfer.retarget import Retarget
from transfer.station import Station


class Window(Reserve):
    """Search every admissible term anew at the very same short cadence.

    No archived winners, same price screen as the ordinary long search,
    most recent 128 plus the same lag and settlement grace. Retain the
    ordinary policy, its priority, two-term cap and unique occupancies.
    """
    def learn(self,y):
        Recurrent.learn(self,y)
        if self.steps%self.interval:
            return
        taken={a.lag for a in self.links}
        if len(taken)==self.ledger.limit:
            self.loans=()
            return
        recent=Station(self.d,self.span,self.horizon)
        recent.rows.extend(self.ledger.rows)
        recent.limit=self.horizon
        self.loans=self.select([q for q in recent.fit() if q.lag],taken)


class Teller(Retarget):
    """A direct price table: no forecasts, local prices or short notices."""
    planning=False

    def paid_terms(self,address):
        return (*self.links,*self.loans)

    def step(self,x):
        if self.pending is not None:
            raise ValueError("Missing prior payment")
        bits=tuple(map(int,self.signals(x)))
        address=self.history.address(bits)
        self.history.past.appendleft(bits)
        value=sum(q.quote(address) for q in self.paid_terms(address))
        mean=self.bonus*((value>0)-(value<0))
        action=int(2*self.rng.random()<1+mean)
        self.pending=bits,2*action-1,address,mean
        return action

    def learn(self,y):
        Postal.learn(self,y)
        self.remember()
