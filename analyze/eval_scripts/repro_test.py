"""Is an episode reproducible? Runs the same seeds REPEAT times in one process and compares step by step.
MODEL=path SEEDS=160,166 REPEAT=3 HEIGHT=1 python repro_test.py"""
import sys, os
import torch
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from env_utils import make_metadrive_env
seeds = [int(x) for x in os.environ["SEEDS"].split(",")]; R = int(os.environ.get("REPEAT", "3"))
m = PPO.load(os.environ["MODEL"], device="cpu")
env = make_metadrive_env({"map": "XSSORC", "start_seed": min(seeds), "num_scenarios": max(seeds) - min(seeds) + 1,
                          "height_scale": float(os.environ.get("HEIGHT", "1"))})

def run(seed):
    obs, _ = env.reset(seed=seed); v = env.unwrapped.agent; tr_ = []
    for t in range(1000):
        act, _ = m.predict(obs, deterministic=True)
        tr_.append((obs["image"].copy(), obs["state"].copy(), np.array(act), np.array(v.position)))
        obs, r, te, tr, info = env.step(act)
        if te or tr: break
    return tr_, bool(info.get("arrive_dest")), info.get("route_completion", 0)

for s in seeds:
    runs = [run(s) for _ in range(R)]
    base = runs[0][0]
    print(f"SEED {s} results {[(a, round(c, 2), len(t)) for t, a, c in runs]}", flush=True)
    for k, (tr_, _, _) in enumerate(runs[1:], 1):
        first = None
        for t in range(min(len(base), len(tr_))):
            di = np.abs(base[t][0] - tr_[t][0]).max(); ds = np.abs(base[t][1] - tr_[t][1]).max()
            dp = np.abs(base[t][3] - tr_[t][3]).max()
            if di > 0 or ds > 0 or dp > 0:
                first = (t, float(di), float(ds), float(dp), float(np.abs(base[t][2] - tr_[t][2]).max())); break
        print(f"  run{k} vs run0: first diff (step, img, state, pos, action) = {first}", flush=True)
env.close()
