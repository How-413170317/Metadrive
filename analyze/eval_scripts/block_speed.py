"""Mean / max speed per block. MODEL=path SEEDS=51-70 HEIGHT=1"""
import sys, os, re, collections
import torch
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from env_utils import make_metadrive_env
from xssorc_eval_blocked import BLOCKED
a, b = map(int, os.environ["SEEDS"].split("-"))
m = PPO.load(os.environ["MODEL"], device="cpu")
env = make_metadrive_env({"map": "XSSORC", "start_seed": a, "num_scenarios": b - a + 1, "height_scale": 1.0})
sp = collections.defaultdict(list)
for s in range(a, b + 1):
    if s in BLOCKED: continue
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent
    for t in range(1000):
        obs, r, te, tr, info = env.step(m.predict(obs, deterministic=True)[0])
        mm = re.match(r"\d+([A-Za-z])", v.lane_index[1]); sp[mm.group(1) if mm else "start"].append(v.speed_km_h)
        if te or tr: break
print("SPEED", os.path.basename(os.environ["MODEL"]), " ".join(f"{k}: mean {np.mean(x):.1f} p95 {np.percentile(x,95):.1f}" for k, x in sorted(sp.items())), flush=True)
env.close()
