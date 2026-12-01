"""Lanes and steering on the approach to C. MODEL=path SEEDS=166,175 HEIGHT=1"""
import sys, os
import torch
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from env_utils import make_metadrive_env
seeds = [int(x) for x in os.environ["SEEDS"].split(",")]
m = PPO.load(os.environ["MODEL"], device="cpu")
env = make_metadrive_env({"map": "XSSORC", "start_seed": min(seeds), "num_scenarios": max(seeds) - min(seeds) + 1, "height_scale": 1.0})
for s in seeds:
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent; rows = []
    for t in range(1000):
        act = m.predict(obs, deterministic=True)[0]
        ln = v.lane; lon, lat = ln.local_coordinates(v.position)
        if "5R" in v.lane_index[0] or "6C" in v.lane_index[1]:
            rows.append(f"t{t} {v.lane_index} lon {lon:.0f}/{ln.length:.0f} lat {lat:+.2f} v {v.speed_km_h:.0f} steer {act[0]:+.2f}")
        obs, r, te, tr, info = env.step(act)
        if te or tr or "6C0_1_" in v.lane_index[0]: break
    print(f"=== seed {s} arrive {info.get('arrive_dest')} route {v.navigation.checkpoints}")
    for h in rows[::3]: print("  ", h)
env.close()
