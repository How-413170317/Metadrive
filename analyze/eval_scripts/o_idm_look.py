"""LookaheadIDM on XSSORC: does a longer steering preview fix the O entry?
SEEDS=52,191 LOOKS=1,3,5,8 BLOCKS=O KD=3.5 python o_idm_look.py   (LOOK 0 = stock IDMPolicy)"""
import sys, os
import torch
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from env_utils import make_metadrive_env
from idm_lookahead import LookaheadIDM
from metadrive.policy.idm_policy import IDMPolicy
seeds = [int(x) for x in os.environ["SEEDS"].split(",")]
looks = [float(x) for x in os.environ.get("LOOKS", "1,3,5,8").split(",")]
blocks = os.environ.get("BLOCKS", "O"); blocks = None if blocks == "ALL" else set(blocks)
kd = os.environ.get("KD"); kd = float(kd) if kd else None
env = make_metadrive_env({"map": os.environ.get("MAP", "XSSORC"), "start_seed": min(seeds), "num_scenarios": max(seeds) - min(seeds) + 1, **({} if os.environ.get("HEIGHT") == "orig" else {"height_scale": float(os.environ.get("HEIGHT", 1))}), **({"traffic_density": float(os.environ["TRAFFIC"])} if os.environ.get("TRAFFIC") else {})})
for L in looks:
    res = {}
    for s in seeds:
        obs, _ = env.reset(seed=s); v = env.unwrapped.agent; idm = IDMPolicy(v, 0) if L == 0 else LookaheadIDM(v, 0, look=L, blocks=blocks, k_d=kd); smax = 0.0
        for t in range(1000):
            act = np.clip(np.array(idm.act(), dtype=np.float32), -1, 1)
            if "O" in v.lane_index[0] or "O" in v.lane_index[1]: smax = max(smax, abs(float(act[0])))
            obs, r, te, tr, info = env.step(act)
            if te or tr: break
        out = "ARRIVE" if info.get("arrive_dest") else f"FAIL@{v.lane_index[0]} " + ("crash_vehicle" if info.get("crash_vehicle") else "crash" if info.get("crash") else "out_of_road" if info.get("out_of_road") else "timeout")
        res[s] = out
        print(f"LOOK {L:g} SEED {s} {out} O-max|steer| {smax:.2f}", flush=True)
    o = [s for s, r in res.items() if r.startswith("FAIL@4O") or r.startswith("FAIL@3S")]
    print(f"TOTAL look {L:g} blocks {blocks} kd {kd}: arrive {sum(r == 'ARRIVE' for r in res.values())}/{len(seeds)}, O fails {len(o)} {o}", flush=True)
env.close()
