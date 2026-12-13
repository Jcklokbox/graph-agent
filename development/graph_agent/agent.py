"""One controller, two clocks: choose first, then learn from the real outcome."""

import numpy as np

from .decision import Decision, Plan
from .planning import plan
from .reward import RewardMemory
from .world import CANONICAL, make_factor


class Agent:
    """Online learner for anonymous observations with a distinguished value coordinate.

    Call step(x), take the returned action, then learn(y) exactly once.
    last_decision is the explanation of that actual choice, even after learn().
    """

    def __init__(self, n_inputs, n_actions, value_index, seed=0, *, draws=5, posterior=False):
        self.factor = make_factor(CANONICAL, n_inputs, n_actions, value_index, seed)
        self.factor.reward = RewardMemory(self.factor.J, n_actions, self.factor.D)
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 541]))
        self.draws = draws
        self.posterior = posterior
        self.pending = None
        self.last_decision: Decision | None = None

    @property
    def reward(self) -> RewardMemory:
        return self.factor.reward

    def plan(self, observation, uniforms) -> Plan:
        """Pure query. Explicit draws let a diagnostic compare choices without advancing RNGs."""
        return plan(self.factor, observation, uniforms)

    def step(self, x) -> int:
        if self.pending is not None:
            raise RuntimeError("learn the last transition before stepping")
        uniforms = self.rng.random((self.draws, self.factor.J + 4))
        if self.posterior:
            # The old, non-default API sampled an unused phase posterior.
            # Only its RNG position was observable by this controller.
            self.rng.random(self.reward.C)
            self.rng.standard_normal((self.reward.C, 2))

        forecast = self.plan(x, uniforms)
        action = int(self.rng.choice(np.asarray(forecast.ties)))
        self.last_decision = Decision(action, forecast)
        self.factor.predict(x, action)  # Only the chosen action opens a real prediction cache.
        self.pending = (x, action)
        return action

    def learn(self, y):
        if self.pending is None:
            raise RuntimeError("no action transition pending")
        x, action = self.pending
        self.factor.learn(x, action, y)
        self.pending = None
