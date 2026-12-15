"""Observer only: do not supply reference coordinates to the policy.

Record observations while only one of two paid services is open and
the other interpretation of its input would lead to a different action.
Separate policy and instrumentation. Verify the factual control by tape.
"""
from statistics import fmean
from time import process_time

from transfer.reserve import signature


def address(w,h,changed):
    def port(n):
        k=w.order.index(n)
        return k+int(k>=w.port)
    arg=h^changed
    column=port(arg)
    if h:
        column+=(len(w.order)+1)*(2+2*port(6)+int(not w.offset[6]))
    key=w.delays[h],column,port(2+h),1-2*w.offset[2+h]
    return key,1-2*w.offset[arg]


def metered(w,name,cls):
    rows=[]
    class Record(cls):
        def step(self,x):
            a=super().step(x)
            if self.steps<w.off+512:
                direct={signature(q):q.price for q in (*self.links,*self.loans)}
                rows.append((1-self.pending[-1]**2,direct,self.slow_mean))
            return a
    r=w.external(name,{name:Record})
    start=process_time()
    if len(rows)!=w.off+512:
        raise ValueError("Incomplete measurement")
    observations=[]
    state=w.start
    for j,(variance,found,mean) in enumerate(rows):
        h=state[4]
        eligible=h!=state[0] and w.wires["same"][j][h]!=w.wires["both"][j][h]
        switched=w.treatment in ("silent","sync") and w.on<=j<w.off
        key,sign=address(w,h,switched)
        quote=found.get(key,0)*sign>0
        target=w.targets[j] if h else w.stream[j][0][0]
        observations.append((eligible,variance,quote,mean*target>0,mean==0))
        state=w.advance(j,2*int(r["tapes"][0][j])-1,state)
    for label,at in (("switch",w.on),("middle",w.off-512),("return",w.off)):
        values=[z for z in observations[at:at+512] if z[0]]
        for col,k in enumerate(("variance","correct_term","slow_direction","slow_tie"),1):
            r["extra"][label+"_"+k]=100*fmean(z[col] for z in values)
    w.probe_cpu+=process_time()-start
    return r
