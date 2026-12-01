"""Lane used in each block vs. failure, IDM driving. MAP=XSSORC SEEDS=51-100"""
import sys, os, collections
import torch
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from metadrive.policy.idm_policy import IDMPolicy
from env_utils import make_metadrive_env
a, b = map(int, os.environ["SEEDS"].split("-"))
env = make_metadrive_env({"map": os.environ["MAP"], "start_seed": a, "num_scenarios": b - a + 1, "height_scale": 1.0})
tab = collections.Counter()
for s in range(a, b + 1):
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent; idm = IDMPolicy(v, s); seen = {}
    for t in range(1000):
        li = v.lane_index
        if li[0] in ("5R0_0_", "4O0_0_", "3S0_0_"):  # R main segment, O entry, S before O
            seen.setdefault(li[0], li[2])
        raw = np.array(idm.act(), dtype=np.float32)
        obs, r, te, tr, info = env.step(np.clip(raw, -1, 1))
        if te or tr: break
    fail = None if info.get("arrive_dest") else v.lane_index[0]
    print(f"SEED {s} lanes {seen} fail_at {fail} fail_lane {v.lane_index[2] if fail else '-'} pos {np.round(v.position,1)}", flush=True)
env.close()
