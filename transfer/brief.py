"""Two shorter-clock alternatives; no detection of change points."""
from transfer.reassign import Borrow,Search


class ShortMemory(Borrow):
    """Forget old cash, old nomination rows and old dynamics together."""
    window=320


class Recent(Search):
    """Shorten only the menu reassessment, not nomination or physics."""
    def assess(self,data,pair):
        x,a,y=data
        return super().assess((x,a,y[-320:]),pair)


class ShortTrial(Borrow):
    bank=Recent
