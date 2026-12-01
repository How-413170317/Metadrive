"""C-block curve geometry vs. outcome. MODEL=path SEEDS=151-200 HEIGHT=1 python c_curve_stats.py"""
import sys, os
import torch
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from env_utils import make_metadrive_env
from xssorc_eval_blocked import BLOCKED
a, b = map(int, os.environ["SEEDS"].split("-"))
m = PPO.load(os.environ["MODEL"], device="cpu")
env = make_metadrive_env({"map": "XSSORC", "start_seed": a, "num_scenarios": b - a + 1, "height_scale": 1.0})
for s in range(a, b + 1):
    if s in BLOCKED: continue
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent; net = env.unwrapped.current_map.road_network
    geo = []
    for f, t in (("5R0_1_", "6C0_0_"), ("6C0_0_", "6C0_1_")):
        ln = net.graph[f][t][0]
        dth = (ln.heading_theta_at(ln.length) - ln.heading_theta_at(0) + np.pi) % (2 * np.pi) - np.pi
        geo.append(f"len{ln.length:.0f} turn{np.degrees(dth):+.0f}deg R{(ln.length / abs(dth)) if abs(dth) > 1e-3 else 0:.0f}")
    entry = None; maxsteer = 0; inC = False
    for t in range(1000):
        act, _ = m.predict(obs, deterministic=True)
        if v.lane_index[0] in ("5R0_1_", "6C0_0_"):
            if entry is None: entry = (v.lane_index[2], round(v.speed_km_h))
            maxsteer = max(maxsteer, abs(float(act[0])))
        obs, r, te, tr, info = env.step(act)
        if te or tr: break
    res = "ARRIVE" if info.get("arrive_dest") else f"FAIL@{v.lane_index[0]}"
    print(f"SEED {s} {res:14s} C-entry lane/speed {entry} max|steer| {maxsteer:.2f} | {geo[0]} | {geo[1]}", flush=True)
env.close()
