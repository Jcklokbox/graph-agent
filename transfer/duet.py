"""Ask every sign at the *same* event and delay, including never-paid signs.

No rescue of a missing role here: as before, only previously archived
ports can compete for that. Only the current cash vote may change the
meaning of a live role. Share its issued terms with the settlement and
cheap cash-only control, not with the physical planning machinery.
"""
from transfer.cleared import Cleared
from transfer.debate import Debate
from transfer.desk import Teller


class Open(Debate):
    """Let a fully new sign compete after a role has been nominated."""
    def rivals(self):
        return range(self.d)


class Duet(Open,Cleared):
    """Restore the long account on the support of its actual signed offers."""


class Ordinary(Duet):
    """A dangerous shortcut: treat all ordinary choices like surprises."""
    randomized=False


class Purse(Open,Teller):
    """Delayed prices alone; no planning, notices, local prices or veto."""


class Balance(Ordinary):
    """Use pre-payment running cash in the ordinary voter, as in Centered."""
    centered=True
