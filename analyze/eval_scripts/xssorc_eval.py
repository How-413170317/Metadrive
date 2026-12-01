"""XSSORC eval split into all seeds / solvable seeds (no foreign solid line across every lane).
MODEL=path SEEDS=51-100 HEIGHT=1 [TRAFFIC=0.1] python xssorc_eval.py  (no HEIGHT = original terrain)"""
import sys, os, collections
import torch
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from env_utils import make_metadrive_env
# From phantom_lines.py: seeds whose route is fully crossed by a foreign solid line (cannot arrive).
BLOCKED = {4, 6, 9, 10, 13, 14, 18, 26, 27, 30, 31, 33, 34, 35, 37, 41, 42, 43, 47, 48, 49,
           56, 59, 60, 63, 65, 66, 68, 72, 73, 74, 76, 77, 78, 81, 82, 83, 85, 87, 92, 93, 94, 98, 100,
           153, 156, 158, 161, 162, 164, 165, 172, 176, 181, 185, 186, 188, 192, 196, 197, 200}  # 101-150 not scanned (RL training seeds)
# 201-400: phantom_lines.py FULL seeds, saved in analyze/eval_scripts/blocked_201_400.txt
_bf = os.path.join(os.path.dirname(__file__), "blocked_201_400.txt")
if os.path.exists(_bf):
    BLOCKED |= {int(x) for x in open(_bf).read().split()}
a, b = map(int, os.environ["SEEDS"].split("-")); H = os.environ.get("HEIGHT"); TR = os.environ.get("TRAFFIC")
m = PPO.load(os.environ["MODEL"], device="cpu")
env = make_metadrive_env({"map": "XSSORC", "start_seed": a, "num_scenarios": b - a + 1, **({"height_scale": float(H)} if H else {}), **({"traffic_density": float(TR)} if TR else {})})
arr = {True: 0, False: 0}; n = {True: 0, False: 0}; comp = {True: 0.0, False: 0.0}; where = collections.Counter(); fails = []; why = collections.Counter()
for s in range(a, b + 1):
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent
    for t in range(1000):
        act, _ = m.predict(obs, deterministic=True)
        obs, r, te, tr, info = env.step(act)
        if te or tr: break
    ok = bool(info.get("arrive_dest")); solv = s not in BLOCKED
    arr[solv] += ok; n[solv] += 1; comp[solv] += info.get("route_completion", 0)
    if solv and not ok:
        where[v.lane_index[1][:2]] += 1; fails.append(s)
        why["crash_vehicle" if info.get("crash_vehicle") else "crash" if info.get("crash") else "out_of_road" if info.get("out_of_road") else "timeout"] += 1
N = n[True] + n[False]
tag = (f" H{H}" if H else " H-orig") + (f" T{TR}" if TR else "")
print(f"CHK {os.path.basename(os.environ['MODEL'])} XSSORC {a}-{b}{tag}: all {arr[True]+arr[False]}/{N} comp {100*(comp[True]+comp[False])/N:.0f}%"
      f" | solvable {arr[True]}/{n[True]} comp {100*comp[True]/max(1,n[True]):.0f}% fail_block {dict(where)} why {dict(why)} fails {fails}", flush=True)
env.close()
