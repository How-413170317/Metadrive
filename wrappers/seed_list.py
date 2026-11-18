import random

import gymnasium as gym


class SeedListWrapper(gym.Wrapper):
    """Reset only into scenarios drawn from a fixed list of seeds.

    Used to train on hand-picked scenarios, e.g. only intersection routes
    that require a turn, so that "always go straight" stops paying off.
    Every seed must lie inside the env's [start_seed, start_seed + num_scenarios).
    """

    def __init__(self, env, seeds, rng_seed=None):
        super().__init__(env)
        if not seeds:
            raise ValueError("seeds must contain at least one seed")
        self.seeds = list(seeds)
        self._rng = random.Random(rng_seed)

    def reset(self, *, seed=None, options=None):
        # Ignore the caller's seed: always pick from the allowed list.
        chosen = self._rng.choice(self.seeds)
        return self.env.reset(seed=chosen, options=options)
