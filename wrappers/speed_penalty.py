import re

import gymnasium as gym


class SpeedPenaltyWrapper(gym.Wrapper):
    """Subtract coef * (km/h above the limit) from each step's reward.

    `limits` maps a block letter (X, S, O, R, C) to a speed limit in km/h. The block is taken from
    the node the current lane leads to (e.g. '4O0_1_' -> 'O'); lanes without a letter (the start
    road) and letters without a limit get no penalty. Unlike SpeedCapWrapper this does not touch
    the action, so the policy learns to stay under the limit itself and keeps doing so at test time.
    """

    def __init__(self, env, limits, coef):
        super().__init__(env)
        self.limits = dict(limits)
        self.coef = float(coef)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        agent = self.env.unwrapped.agent
        m = re.match(r"\d+([A-Za-z])", agent.lane_index[1])
        limit = self.limits.get(m.group(1)) if m else None
        penalty = 0.0
        if limit is not None and agent.speed_km_h > limit:
            penalty = self.coef * (agent.speed_km_h - limit)
        info["speed_penalty"] = penalty
        return obs, reward - penalty, terminated, truncated, info
