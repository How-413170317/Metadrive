"""O-roundabout entry lane vs outcome. MODEL=path|idm SEEDS=51-100 HEIGHT=1"""
import sys, os
import torch
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from metadrive.policy.idm_policy import IDMPolicy
from env_utils import make_metadrive_env
from xssorc_eval_blocked import BLOCKED
a, b = map(int, os.environ["SEEDS"].split("-")); M = os.environ["MODEL"]
m = None if M == "idm" else PPO.load(M, device="cpu")
env = make_metadrive_env({"map": "XSSORC", "start_seed": a, "num_scenarios": b - a + 1, "height_scale": 1.0})
for s in range(a, b + 1):
    if s in BLOCKED: continue
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent; idm = IDMPolicy(v, s) if m is None else None
    entry = None; maxs = 0.0; where = None
    for t in range(1000):
        act = np.clip(np.array(idm.act(), dtype=np.float32), -1, 1) if m is None else m.predict(obs, deterministic=True)[0]
        li = v.lane_index
        if entry is None and li[1] == "4O0_0_":
            entry = (li[2], round(v.speed_km_h))
        if "4O" in li[1] or li[1] == "4O0_0_": maxs = max(maxs, abs(float(act[0])))
        obs, r, te, tr, info = env.step(act); where = v.lane_index
        if te or tr: break
    res = "ARRIVE" if info.get("arrive_dest") else f"FAIL@{where[1]}"
    print(f"SEED {s} {res:14s} O-entry lane/speed {entry} max|steer| in O {maxs:.2f}", flush=True)
env.close()
