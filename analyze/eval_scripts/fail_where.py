"""Where does a student fail? MODEL=path MAP=XSSORC SEEDS=51-100 HEIGHT=1 python fail_where.py"""
import sys, os, collections
import torch
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from env_utils import make_metadrive_env
MAP = os.environ["MAP"]; a, b = map(int, os.environ["SEEDS"].split("-")); H = os.environ.get("HEIGHT")
m = PPO.load(os.environ["MODEL"], device="cpu")
env = make_metadrive_env({"map": MAP, "start_seed": a, "num_scenarios": b - a + 1, **({"height_scale": float(H)} if H else {})})
arr = 0; comp = 0; where = collections.Counter(); fails = []
for s in range(a, b + 1):
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent
    for t in range(1000):
        act, _ = m.predict(obs, deterministic=True)
        obs, r, te, tr, info = env.step(act)
        if te or tr: break
    ok = bool(info.get("arrive_dest")); arr += ok; comp += info.get("route_completion", 0)
    if not ok:
        blk = v.lane_index[1][:2]; where[blk] += 1; fails.append(f"{s}:{blk}")
n = b - a + 1
print(f"CHK {os.path.basename(os.environ['MODEL'])} {MAP} {a}-{b}: arrive {arr}/{n} comp {100*comp/n:.0f}% fail_block {dict(where)}", flush=True)
print("FAILS " + " ".join(fails), flush=True)
env.close()
