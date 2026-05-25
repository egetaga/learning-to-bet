"""
Modular DQN betting policy package.
"""

from .constants import EPSILON_ACTIONS, ACTION_LABELS, FEAT_TAU, SKEW_SHRINK_K, KURT_SHRINK_K

__all__ = [
    "EPSILON_ACTIONS",
    "ACTION_LABELS",
    "FEAT_TAU",
    "SKEW_SHRINK_K",
    "KURT_SHRINK_K",
]
