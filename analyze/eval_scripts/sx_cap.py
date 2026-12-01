import sys, os
import torch
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, r"C:\Users\c0973\Desktop\Metadrive")
from env_utils import make_metadrive_env
from distill import route_direction
MAP = os.environ["MAP"]; caps = [float(c) for c in os.environ["CAPS"].split(",")]
m = PPO.load(r"C:\Users\c0973\Desktop\Metadrive\models_backup\ppo_distill_X_round3.zip", device="cpu")
env = make_metadrive_env({"map": MAP, "start_seed": 1, "num_scenarios": 30})
for cap in caps:
    res = {}; ent = []
    for s in range(1, 31):
        obs, _ = env.reset(seed=s); k = route_direction(env)[0].upper(); v = env.unwrapped.agent; e = None
        for t in range(1000):
            a, _ = m.predict(obs, deterministic=True); a = np.array(a, dtype=float)
            if v.speed_km_h > cap: a[1] = -0.5
            obs, r, te, tr, info = env.step(a)
            if e is None and "X" in v.lane_index[1]: e = v.speed_km_h
            if te or tr: break
        r_ = res.setdefault(k, [0, 0]); r_[0] += bool(info.get("arrive_dest")); r_[1] += 1; ent.append(e or 0)
    print(f"CHK {MAP} cap {cap:.0f}: " + "  ".join(f"{k} {a}/{n}" for k, (a, n) in sorted(res.items())) + f"  entry speed avg {np.mean(ent):.0f} km/h", flush=True)
env.close()
