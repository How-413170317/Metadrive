"""Speed-cap test: MODEL=path MAP=SO SEEDS=1-30 CAPS=999,30,35 BLOCK=O python cap_eval.py"""
import sys, os
import torch
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, r"C:\Users\c0973\Desktop\Metadrive")
from env_utils import make_metadrive_env
from distill import route_direction
ONLY = os.environ.get("ONLY", "LSR"); MAP = os.environ["MAP"]; BLOCK = os.environ.get("BLOCK", "X"); caps = [float(c) for c in os.environ["CAPS"].split(",")]
a, b = map(int, os.environ["SEEDS"].split("-"))
m = PPO.load(os.environ["MODEL"], device="cpu")
HEIGHT = os.environ.get("HEIGHT")  # e.g. 1 = flat terrain (models from distill.py --student-height-scale 1)
env = make_metadrive_env({"map": MAP, "start_seed": a, "num_scenarios": b - a + 1, **({"height_scale": float(HEIGHT)} if HEIGHT else {}), **({"traffic_density": float(os.environ["TRAFFIC"])} if os.environ.get("TRAFFIC") else {})})
for cap in caps:
    res = {}; ent = []; comp = 0; why = {}
    for s in range(a, b + 1):
        obs, _ = env.reset(seed=s); k = route_direction(env)[0].upper(); v = env.unwrapped.agent; e = None
        if k not in ONLY: continue
        for t in range(1000):
            act, _ = m.predict(obs, deterministic=True); act = np.array(act, dtype=float)
            if v.speed_km_h > cap: act[1] = -0.5
            obs, r, te, tr, info = env.step(act)
            if e is None and BLOCK in v.lane_index[1]: e = v.speed_km_h
            if te or tr: break
        ok = bool(info.get("arrive_dest")); r_ = res.setdefault(k, [0, 0]); r_[0] += ok; r_[1] += 1
        comp += info.get("route_completion", 0); ent.append(e or 0)
        w = next((x for x in ("arrive_dest", "out_of_road", "crash_vehicle", "crash_sidewalk", "max_step") if info.get(x)), "?"); why[w] = why.get(w, 0) + 1
    print(f"CHK {MAP} {os.path.basename(os.environ['MODEL'])} cap {cap:.0f}: " + "  ".join(f"{k} {x}/{n}" for k, (x, n) in sorted(res.items()))
          + f"  comp {100*comp/max(1,sum(n for _, n in res.values())):.0f}%  entry {np.mean(ent):.0f} km/h  {why}", flush=True)
env.close()
