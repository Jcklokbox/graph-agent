"""Historical controller switches. Not imported by the active agent."""
import re
import numpy as np
from graph_agent.world import CANONICAL, H_GRID, FactorModel as World, tonic_log_odds

def make_factor(name, n, actions, value, seed=0):
    """One configuration; only the dev particle count may differ."""
    match = re.fullmatch(rf"{CANONICAL}(?:-N([1-9][0-9]*))?", name)
    if match is None:
        raise ValueError(f"unknown factor configuration {name!r}; expected {CANONICAL}[-N<count>]")
    return FactorModel(n, actions, value, seed, N=int(match[1] or 200),
                       lags=range(5), own_lags=(0, 1, 2), k=5, process=True, cond=True)


class FactorModel(World):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_successor = False
        self.action_roles = None
        self.reward_hybrid = False
        self.reward_control = False
        self.reward_phase = False
        self.reward_optimistic = False
        self.reward_event = False

    def attach_reward(self, diagonal=False, successor=False, action_roles=False, hybrid=False, controlled=False, phase=False, exception=False, optimistic=False, event=False, *, event_reward_factory=None):
        from legacy.models.factor_reward import BoundedReward, CausalReward, DiagonalReward, EventReward, ExceptionReward, HybridReward, OptimisticReward, OutcomeReward, PhaseReward
        if self.reward is not None:
            raise RuntimeError('reward member already attached')
        if event_reward_factory is not None and not event:
            raise ValueError('a custom event reward requires event planning')
        event_reward = EventReward if event_reward_factory is None else event_reward_factory
        cls = DiagonalReward if diagonal else BoundedReward
        phase = phase or exception or optimistic or event
        self.reward_successor = successor or hybrid or controlled or phase
        self.reward_hybrid = hybrid
        self.reward_control = controlled or phase
        self.reward_phase = phase
        self.reward_optimistic = optimistic
        self.reward_event = event
        self.reward = (event_reward(self.J,self.A,self.D) if event else
                       OptimisticReward(self.J,self.A,self.D) if optimistic else
                       ExceptionReward(self.J,self.A,self.D) if exception else
                       PhaseReward(self.J,self.A,self.D) if phase else
                       CausalReward(self.J,self.A,self.D) if controlled else
                       HybridReward(self.J,self.A,self.D) if hybrid else
                       OutcomeReward(self.J) if successor else cls(self.J,self.A,self.D))
        if action_roles:
            self.action_roles = np.zeros((self.J,self.A,2))
            self._action_role_score = np.zeros(self.J)
            self._action_past = None

    def two_step_values(self, x, uniforms, theta=None):
        """Action values from the factor's own sensory and real-reward members."""
        if self.reward is None:
            raise RuntimeError('real reward member not attached')
        if self.reward_event:
            from legacy.models.factor_rollout import event_values
            return event_values(self,x,uniforms)
        if self.reward_optimistic:
            from legacy.models.factor_rollout import optimistic_values
            return optimistic_values(self,x,uniforms)
        if self.reward_phase:
            from legacy.models.factor_rollout import phase_values
            return phase_values(self,x,uniforms,theta)
        if self.reward_successor:
            from legacy.models.factor_rollout import outcome_values
            return outcome_values(self,x,uniforms,theta)
        from graph_agent.sensory.projection import factor_current
        from graph_agent.sensory.projection import conditional_draws
        b=self._bits(x)
        quiet = not b[~self.slow].any()
        out=np.empty(self.A)
        for a,(w,q,slow_p,_) in enumerate(factor_current(self,x)):
            y=conditional_draws(w,q,self.slow,slow_p,quiet,uniforms)
            root=self.reward.root(b,self.hist,a,theta)
            out[a]=self.reward.utility(root,a,y,b,self.hist,theta)
        return out

    def _observe_place(self, b):
        """Compare a long-dwell copy process to a fitted Bernoulli continuation.

        A prior on the common tonic dwell rate shares evidence between
        channels, while each phasic channel has its own uniform-Beta
        continuation rate. Role assignments are MAP and can be revised.
        """
        now = b > .5
        idx = np.flatnonzero(self.last_bits)
        if idx.size:
            on = now[idx]
            grid = np.asarray(H_GRID)[None, :]
            self._role_log[idx] += np.log(np.where(on[:, None], 1. - grid, grid))
            ct = self._on_counts[idx]
            self._phasic_log[idx] += np.log((ct[np.arange(len(idx)), on.astype(int)] + 1.)
                                           / (ct.sum(1) + 2.))
            self._on_counts[idx, on.astype(int)] += 1.
            null = self._phasic_log
            if self.action_roles is not None and self._action_past is not None:
                a = self._action_past
                c = self.action_roles[idx,a]
                self._action_role_score[idx] += np.log((c[np.arange(len(idx)),on.astype(int)] + 1.)
                                                        / (c.sum(1) + 2.))
                self.action_roles[idx,a,on.astype(int)] += 1.
                null = np.logaddexp(null,self._action_role_score) - np.log(2.)
            self.slow = tonic_log_odds(self._role_log,null) > 0.
        self.last_bits = now
        return self._signature(b)

    def learn(self, x, a, y):
        b, bn = self._bits(x), self._bits(y)
        if self.reward is not None:
            if self.reward_hybrid or self.reward_control:
                self.reward.learn_joint(b,self.hist,a,y[self.v],bn)
            elif self.reward_successor:
                self.reward.learn(bn,(),0,y[self.v])
            else:
                self.reward.learn(b,self.hist,a,y[self.v])
        self.learn_sensory(x, a, y)
        if self.action_roles is not None:
            self._action_past = a
