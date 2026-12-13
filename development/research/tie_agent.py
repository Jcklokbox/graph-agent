"""Opt-in arbitration with the real graph_agent.Agent. Not an installed default."""

from dataclasses import dataclass
from math import log
from random import Random

from graph_agent import Agent, Alternative, Decision, Plan
from research.distinctions import Attempt, fit
from research.opportunity import Offer, compare
from research.signal_agent import MotionEvidence, SignalAgent, SignalOffer


@dataclass(frozen=True, slots=True, kw_only=True)
class SecondaryPlan(Plan):
    """The acting secondary plan. Retain the intact primary in its own units."""

    primary: Plan
    offer: Offer | SignalOffer

    @property
    def ties(self):
        return self.offer.ties


@dataclass(frozen=True, slots=True)
class Arbitration(Decision):
    log_control: float | None = None

    def explain(self):
        if self.log_control is None:
            reason = "exact tie"
        else:
            reason = f"log evidence for action-dependent arrivals {self.log_control:.4f} vs {log(20):.4f}"
        if not isinstance(self.plan, SecondaryPlan):
            return f"Primary selected: {reason}.\n" + Decision.explain(self)
        primary = self.plan.primary
        return (
            f"Primary {primary.projection}: {reason}; scores {tuple(map(float, primary.scores))}.\n"
            + self.plan.offer.explain(self.action)
        )


def local_plan(primary, offer):
    """No addition or comparison across the two score scales."""
    label = "local revisits" if isinstance(offer, Offer) else "answer before response"
    alternatives = tuple(
        Alternative(
            action=a,
            score=score,
            route=label,
            immediate=offer.now[a],
            continuation=score - offer.now[a],
            before_pull=score,
            pull=0.0,
            optimistic=score,
            fixed=None,
            option=None,
        )
        for a, score in enumerate(offer.scores)
    )
    return SecondaryPlan(alternatives=alternatives, projection=label, primary=primary, offer=offer)


class BinaryAgent(Agent):
    """By default leave strict preferences to Agent. Learn from all real choices.

    The research domain has two actions, binary sensors and binary rewards.
    The initial observation's reward can be unknown (e.g. 0.5). The original
    step still chooses the action, opens the sole prediction and sets pending.
    """

    def __init__(self, sensors, seed):
        super().__init__(sensors + 1, 2, sensors, seed)
        self.sensors = sensors

    def _control(self, origin):
        return None  # only exact ties delegate by default

    def _offer(self, origin):
        raise NotImplementedError

    def _record(self, event):
        raise NotImplementedError

    def _origin(self, x):
        if len(x) != self.sensors + 1 or any(v not in (0, 1) for v in x[:-1]):
            raise ValueError("Expected binary sensors before a final reward")
        return tuple(map(int, x[:-1]))

    def plan(self, observation, uniforms):
        origin = self._origin(observation)
        primary = super().plan(observation, uniforms)
        evidence = self._control(origin)
        use_primary = len(primary.ties) == 1 if evidence is None else evidence > log(20)
        if use_primary:
            return primary
        return local_plan(primary, self._offer(origin))

    def step(self, x):
        action = super().step(tuple(x))
        plan = self.last_decision.plan
        evidence = self._control(self._origin(self.pending[0]))
        if isinstance(plan, SecondaryPlan) or evidence is not None:
            self.last_decision = Arbitration(action, plan, evidence)
        return action

    def learn(self, y):
        if self.pending is None:
            raise RuntimeError("no action transition pending")
        x, action = self.pending
        destination = self._origin(y)
        if y[-1] not in (0, 1):
            raise ValueError("Expected binary reward")
        super().learn(y)
        self._record(Attempt(self._origin(x), action, int(y[-1]), destination))


class TieAgent(BinaryAgent):
    """Use a short horizon in the currently selected reward leaf."""

    def __init__(self, sensors, seed=0, *, visits=6, tabulated=False):
        super().__init__(sensors, seed)
        if type(visits) is not int or visits < 1:
            raise ValueError("Expected a positive number of visits")
        self.visits = visits
        self.tabulated = tabulated
        self.history = []

    def _offer(self, origin):
        tree = fit(self.history, [e.reward for e in self.history], 2, tabulated=self.tabulated)
        return compare(tree, origin, self.visits)

    def _record(self, event):
        self.history.append(event)


class SignalTieAgent(BinaryAgent):
    """Price an answer at the next arrival, only when the primary is indifferent."""

    def __init__(self, sensors, seed=0, *, revision="shared", anticipate=True):
        super().__init__(sensors, seed)
        self.signal = SignalAgent(sensors, seed, revision=revision, anticipate=anticipate)
        # One independent draw seed per real transition, including strict ones.
        # Asking a question twice cannot advance either learner's RNG.
        self.draw_seed = self.signal.rng.getrandbits(128)

    def _offer(self, origin):
        return self.signal.offer(origin, Random(self.draw_seed))

    def _record(self, event):
        self.signal._record(event.origin, event.action, event.reward, event.destination)
        self.draw_seed = self.signal.rng.getrandbits(128)


class MotionAgent(SignalTieAgent):
    """Experimental alternative to tie-breaking; can supersede a strict primary.

    When actions predict where we go, keep the full graph controller.
    Otherwise ask what the observed reward can buy at the next choice.
    The two score scales are never added. Both learn every actual event.
    Set local=True to ask about motion only from the current frame.
    """

    def __init__(self, sensors, seed=0, *, revision="shared", anticipate=True, local=False):
        super().__init__(sensors, seed, revision=revision, anticipate=anticipate)
        self.local = local
        self.motion = MotionEvidence(sensors)

    def _control(self, origin):
        return self.motion.by_origin[origin] if self.local else self.motion.log_ratio

    def _record(self, event):
        super()._record(event)
        self.motion.learn(event.origin, event.action, event.destination)
