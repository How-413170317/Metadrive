import sys
import torch
from stable_baselines3 import PPO
sys.path.insert(0, r"C:\Users\c0973\Desktop\Metadrive")
from env_utils import make_metadrive_env
LEFT = {54,57,59,62,63,64,65,66,67,69,73,74,75,76,78,79,80}
SEEDS = range(51, 81)
env = make_metadrive_env({"map": "SC", "start_seed": 51, "num_scenarios": 30})
for p in sys.argv[1:]:
    m = PPO.load(p, device="cpu"); res = {"L": [0, 0], "R": [0, 0]}; fails = []
    for s in SEEDS:
        obs, _ = env.reset(seed=s)
        for t in range(1000):
            a, _ = m.predict(obs, deterministic=True)
            obs, r, te, tr, info = env.step(a)
            if te or tr: break
        k = "L" if s in LEFT else "R"; ok = bool(info.get("arrive_dest"))
        res[k][0] += ok; res[k][1] += 1
        if not ok: fails.append(f"{s}{k}")
    tag = p.split("\\")[-1].replace(".zip", "")
    print(f"CHK {tag}: L {res['L'][0]}/{res['L'][1]}  R {res['R'][0]}/{res['R'][1]}  fail={' '.join(fails)}", flush=True)
env.close()
