"""Speed cap only on the road before O and inside O. MODEL=path SEEDS=52,58 CAPS=999,25"""
import sys, os
import torch
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from env_utils import make_metadrive_env
seeds = [int(x) for x in os.environ["SEEDS"].split(",")]; caps = [float(c) for c in os.environ["CAPS"].split(",")]
m = PPO.load(os.environ["MODEL"], device="cpu")
env = make_metadrive_env({"map": "XSSORC", "start_seed": min(seeds), "num_scenarios": max(seeds) - min(seeds) + 1, "height_scale": 1.0})
for cap in caps:
    out = []
    for s in seeds:
        obs, _ = env.reset(seed=s); v = env.unwrapped.agent; ent = None
        for t in range(1000):
            act = np.array(m.predict(obs, deterministic=True)[0], dtype=float); li = v.lane_index
            near_o = "4O" in li[1] or li[1] == "3S0_0_"
            if near_o and v.speed_km_h > cap: act[1] = -0.5
            if ent is None and li[1] == "4O0_0_": ent = round(v.speed_km_h)
            obs, r, te, tr, info = env.step(act)
            if te or tr: break
        out.append(f"{s}:{'OK' if info.get('arrive_dest') else 'F@' + v.lane_index[1]}({ent})")
    print(f"CAP {cap:.0f}: {sum('OK' in o for o in out)}/{len(seeds)}  " + " ".join(out), flush=True)
env.close()
