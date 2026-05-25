"""
Shared constants for the DQN betting policy package.
"""

import numpy as np

# Discrete action space (used for plotting/logging)
EPSILON_ACTIONS = np.array([0.5, 1.0, 2.0], dtype=np.float32)
ACTION_LABELS = [
    r"$\dfrac{\widehat{\text{Kelly}}}{2}$",
    r"$\widehat{\text{Kelly}}$",
    r"$\text{All-in}$",
]

# Feature engineering knobs
FEAT_TAU = 0.05
SKEW_SHRINK_K = 25.0
KURT_SHRINK_K = 50.0
