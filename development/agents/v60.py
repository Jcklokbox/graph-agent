"""Compatibility import for scripts written before graph_agent became a package."""
from graph_agent import Agent
from graph_agent.reward import RewardMemory as JointReward

__all__ = ["Agent", "JointReward"]
