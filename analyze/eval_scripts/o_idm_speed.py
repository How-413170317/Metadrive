"""Can IDM pass the O entry with a lower target speed? IDM's NORMAL_SPEED is lowered only near/in O
(lane leads to a 3S or 4O node, or is inside 4O); 30 km/h elsewhere.
SEEDS=52,67 SPEEDS=30,25,20,15 python o_idm_speed.py"""
import sys, os, re
import torch
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from metadrive.policy.idm_policy import IDMPolicy
from env_utils import make_metadrive_env
seeds = [int(x) for x in os.environ["SEEDS"].split(",")]
speeds = [float(x) for x in os.environ.get("SPEEDS", "30,25,20,15").split(",")]
LEAD = os.environ.get("LEAD", "3S")  # LEAD=2S also slows down on the 2S road
def near_o(v):
    a, b = v.lane_index[0], v.lane_index[1]
    if LEAD == "2S" and re.match(r"\d+S", b) and b.startswith("3S"): return True
    return bool(re.match(r"\d+O", b) or re.match(r"\d+O", a) and not re.match(r"\d+R", b))
env = make_metadrive_env({"map": "XSSORC", "start_seed": min(seeds), "num_scenarios": max(seeds) - min(seeds) + 1, "height_scale": 1.0})
for sp in speeds:
    res = []
    for s in seeds:
        obs, _ = env.reset(seed=s); v = env.unwrapped.agent; idm = IDMPolicy(v, 0); vmax = 0.0; smax = 0.0; ventry = None
        for t in range(1500):
            idm.NORMAL_SPEED = sp if near_o(v) else 30
            act = np.clip(np.array(idm.act(), dtype=np.float32), -1, 1)
            if ventry is None and v.lane_index[0].startswith("4O"): ventry = v.speed_km_h
            if near_o(v): vmax = max(vmax, v.speed_km_h); smax = max(smax, abs(float(act[0])))
            obs, r, te, tr, info = env.step(act)
            if te or tr: break
        out = "ARRIVE" if info.get("arrive_dest") else f"FAIL@{v.lane_index[0]}"
        res.append(out)
        print(f"SPEED {sp:.0f} SEED {s} {out} O-entry-speed {ventry if ventry is None else round(ventry)} O-max|steer| {smax:.2f} steps {t}", flush=True)
    passed = sum(r == "ARRIVE" for r in res)
    o_fail = sum(r.startswith("FAIL@4O") or r.startswith("FAIL@3S") for r in res)
    print(f"TOTAL speed {sp:.0f}: arrive {passed}/{len(seeds)}, fail in/near O {o_fail}", flush=True)
env.close()
