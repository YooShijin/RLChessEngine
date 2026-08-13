"""
Forward-view TD lambda return.

Given a single trajectory of rewards and value estimates, this blends the
one-step bootstrap and the full return into a single target per step. The
knob is lambda: 0 is pure one-step TD, 1 is the full Monte Carlo return,
in between mixes them.

Important: this function assumes every value in `values` is already in ONE
consistent perspective (we normalise everything to White's point of view
before calling it, over in tree_search.py). That is why there is no sign
flipping here. Keeping the perspective handling in the caller makes this
function trivial to reason about and to unit test.
"""

import numpy as np


def lambda_returns(rewards, values, gamma, lambda_):
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    n = len(rewards)
    out = np.zeros(n, dtype=np.float32)

    # Last step has nothing after it, so its target is just its own reward
    # (which for us is the terminal outcome, or the bootstrap value if the
    # rollout was cut short before the game ended).
    out[n - 1] = rewards[n - 1]

    # Walk backwards, folding each step's one-step estimate together with
    # the return we already computed for the step after it.
    for t in range(n - 2, -1, -1):
        bootstrap = values[t + 1]
        out[t] = rewards[t] + gamma * ((1.0 - lambda_) * bootstrap + lambda_ * out[t + 1])
    return out
