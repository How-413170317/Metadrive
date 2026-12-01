import gymnasium as gym
import numpy as np


class SpeedCapWrapper(gym.ActionWrapper):
    """Brake whenever the car is above `cap_km_h`.

    Same rule as the speed-capped teachers in distill.py (`PATH@capN`) and the cap tests, so a
    policy trained under this cap can later be distilled with `@capN` and learn to brake itself.
    """

    def __init__(self, env, cap_km_h, brake=-0.5):
        super().__init__(env)
        self.cap_km_h = float(cap_km_h)
        self.brake = float(brake)

    def reset(self, *, seed=None, options=None):
        return self.env.reset(seed=seed, options=options)

    def action(self, action):
        action = np.array(action, dtype=np.float32).copy()
        if self.env.unwrapped.agent.speed_km_h > self.cap_km_h:
            action[1] = self.brake
        return action
