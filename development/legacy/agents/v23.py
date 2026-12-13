"""Factor-only joint outcome and contextual reward prototype (D-70)."""
from legacy.agents.v21 import Agent as Controller


class Agent(Controller):
    def __init__(self,n_inputs,n_actions,value_index,seed=0,*,draws=3,posterior=True):
        super().__init__(n_inputs,n_actions,value_index,seed,draws=draws,
                         posterior=posterior,action_roles=True,hybrid=True)
