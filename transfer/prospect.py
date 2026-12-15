"""How much would the available choices be worth NEXT time?

Before predicting the next consequence, update remembered observations
with the actual current frame. No imagined reward, action, sensor name
or new parameter. At longer horizons keep the prior uncertainty rather
than assert that a marker cannot arrive. No search over future commands.
"""
from transfer.postal import Projection
from transfer.quotes import Pocket
from transfer.retarget import Retarget


class Prospect(Projection,Retarget):
    """Let known historical terms affect the next opportunity."""


class Snapshot(Prospect):
    """Control: act as if the most recent sign were always the right one."""
    def recorded(self,i):
        return self.history.past[0][i%self.d]
