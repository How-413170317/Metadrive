import sys, os
import torch
from stable_baselines3 import PPO
sys.path.insert(0, r"C:\Users\c0973\Desktop\Metadrive")
from env_utils import make_metadrive_env
from distill import route_direction
ONLY = os.environ.get("ONLY", "LSR"); MAP = os.environ["MAP"]; a, b = map(int, os.environ["SEEDS"].split("-")); SEEDS = range(a, b + 1)
env = make_metadrive_env({"map": MAP, "start_seed": a, "num_scenarios": b - a + 1})
for p in sys.argv[1:]:
    m = PPO.load(p, device="cpu"); res = {}; fails = []; comp = 0
    for s in SEEDS:
        obs, _ = env.reset(seed=s); k = route_direction(env)[0].upper()
        if k not in ONLY: continue
        for t in range(1000):
            act, _ = m.predict(obs, deterministic=True)
            obs, r, te, tr, info = env.step(act)
            if te or tr: break
        ok = bool(info.get("arrive_dest")); r_ = res.setdefault(k, [0, 0]); r_[0] += ok; r_[1] += 1
        comp += info.get("route_completion", 0)
        if not ok: fails.append(f"{s}{k}{info.get('route_completion',0)*100:.0f}")
    tag = p.split("\\")[-1].replace(".zip", "")
    summ = "  ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(res.items()))
    print(f"CHK {MAP} {a}-{b} {tag}: {summ}  comp {100*comp/max(1,sum(v[1] for v in res.values())):.0f}%  fail={' '.join(fails)}", flush=True)
env.close()
