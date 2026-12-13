"""Finite one-event decision information, not optimism about realized payoffs."""
from __future__ import annotations

import numpy as np


from graph_agent.information import log_marginal, model_log_odds, mixed_atoms, posterior_option


class RepeatableInformation:
    """Only the finite current cue bank supplies repeated-test proposals."""
    information_mode='overlay'
    restrict_info_parent=False
    consistent_info_base=False

    def __init__(self,J,A,lag):
        super().__init__(J,A,lag)
        self.info_age=np.arange(1,2*self.replay.maxlen+1,dtype=float)

    def _information_features(self, x, phase):
        baseline=(self.context_x+.5)/(1.+self.context_t)
        allowed=np.ones(self.J,bool)
        allowed[self.slots[self.slots>=0]]=False
        for d,j in enumerate(self.anchors):
            if j<0 or not phase[j] or self.anchor_n[d]<2:
                continue
            p=(self.pair_on[d]+.5)/(1.+self.anchor_n[d])
            good=allowed&(p>baseline)&(p<1.-.5/(1.+self.anchor_n[d]));good[j]=False
            bf=np.where(good,self.assoc[d],-np.inf);m=int(np.argmax(bf))
            freq=(self.onset_total[j]+.5)/(1.+self.total)
            if bf[m]>np.log1p(self.J):
                selected=int(x[m]); freq*=p[m] if selected else 1.-p[m]
                yield self.ctx_atoms[:,d,0,m,selected], self.ctx_amount[:,d,0,m,selected], freq, True, int(j)
            else:
                yield self.ctx_atoms[:,d,0,j,1], self.ctx_amount[:,d,0,j,1], freq, False, int(j)

    def discovery_value(self,q,operator,rule,x,phase,*,root_effect=None):
        # Beta(1, 1) one-step regime hazard: E[(1-h)^k | s unchanged steps]
        # = (s+1)/(s+1+k). Truncate to the bounded local replay horizon.
        scale=1.+self._mode_steps
        horizon=float(np.sum(scale/(scale+self.info_age)))
        out=np.zeros(self.A)
        for counts,amounts,freq,paired,j in self._information_features(x,phase):
            for c in np.flatnonzero(self.control_mass>0.):
                if rule[1][c].any():
                    if not paired or (self.restrict_info_parent and not ((rule[0][c]==j)&rule[1][c]).any()):
                        continue
                reach=operator[:,c]
                if np.ptp(reach)<1e-12:
                    continue
                baseline=q if not self.consistent_info_base or root_effect is None else q-reach*root_effect[c]
                opt=posterior_option(baseline,reach,self.type_count[c],counts[c],amounts[c],
                                     self.center,-np.log(len(self.anchors)),whole_amounts=self.type_sum[c])
                # Reaching the same c is what gathers the evidence. Information
                # available under all actions cannot by itself drive taking risk.
                out=np.maximum(out,(reach-reach.min())*(horizon*freq*opt))
        return out


class SoftEventInformation(RepeatableInformation):
    """Use observed local evidence before a hard credited rule is admitted."""
    scoped_pair_only=False

    def refine_root(self, p, atoms, rule, x, phase):
        base_p,base_atoms=p,atoms
        p=p.copy(); atoms=atoms.copy()
        best=np.full(self.C,-np.inf)
        paired_required=self.scoped_pair_only
        known=rule[1].any(1)
        prior=1./self.B; log_odds=-np.log(len(self.anchors))
        for counts, amounts, _, paired, _ in self._information_features(x,phase):
            if paired_required and not paired:
                continue
            for c in np.flatnonzero((counts.sum(1)>0.)&~known):
                odds=model_log_odds(self.type_count[c],counts[c],prior,log_odds)
                if odds<=best[c]:
                    continue
                best[c]=odds
                p[c],atoms[c]=mixed_atoms(base_p[c],base_atoms[c],counts[c],amounts[c],self.center,odds)
        return (p*atoms).sum(1),p,atoms,np.isfinite(best)
