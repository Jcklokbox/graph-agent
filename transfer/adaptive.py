"""A single callable research controller for changes of price relevance.

The API and timing are identical to Worker. The decision rule is
Amendment from the open exposureclock experiment. It can forecast
a replacement reading on a joint opportunity; it is NOT the default
graph_agent.Agent. Do not assume it can make a new switch on each tick.
"""
from transfer.contradiction import Amendment
from transfer.reassign import Transfer
from transfer.station import port,source
from transfer.worker import Worker


class Adaptive(Worker,Amendment):
    """Use the checked frame and one-call boundary with Amendment's bank."""
    def decision(self):
        record=super().decision()
        for term,q in zip(record["terms"],self.links,strict=True):
            if isinstance(q,Transfer):
                term["replacement"]=source(q.alternative,self.d,self.v)
                term["partner"]=f"sensor[{port(q.partner,self.v)}]={(q.sign+1)//2}"
                term["together"]=q.together
        return record
