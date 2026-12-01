import sys, os
import torch
from stable_baselines3 import PPO
sys.path.insert(0, r"C:\Users\c0973\Desktop\Metadrive")
from env_utils import make_metadrive_env
from distill import route_direction
a, b = map(int, os.environ["SEEDS"].split("-")); SEEDS = range(a, b + 1)
env = make_metadrive_env({"map": "SC", "start_seed": a, "num_scenarios": b - a + 1})
for p in sys.argv[1:]:
    m = PPO.load(p, device="cpu"); res = {"L": [0, 0], "R": [0, 0]}; fails = []
    for s in SEEDS:
        obs, _ = env.reset(seed=s); k = "L" if route_direction(env) == "left" else "R"
        for t in range(1000):
            act, _ = m.predict(obs, deterministic=True)
            obs, r, te, tr, info = env.step(act)
            if te or tr: break
        ok = bool(info.get("arrive_dest")); res[k][0] += ok; res[k][1] += 1
        if not ok: fails.append(f"{s}{k}")
    tag = p.split("\\")[-1].replace(".zip", "")
    print(f"CHK seeds {a}-{b} {tag}: L {res['L'][0]}/{res['L'][1]}  R {res['R'][0]}/{res['R'][1]}  fail={' '.join(fails)}", flush=True)
env.close()
