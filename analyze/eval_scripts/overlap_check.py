"""Does the failure point lie on another road of the same map? SEEDS=52,56,59,65,66,73,78"""
import sys, os
import torch
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from metadrive.policy.idm_policy import IDMPolicy
from env_utils import make_metadrive_env
seeds = [int(x) for x in os.environ["SEEDS"].split(",")]
env = make_metadrive_env({"map": "XSSORC", "start_seed": min(seeds), "num_scenarios": max(seeds) - min(seeds) + 1, "height_scale": 1.0})
for s in seeds:
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent; idm = IDMPolicy(v, s)
    for t in range(1000):
        obs, r, te, tr, info = env.step(np.clip(np.array(idm.act(), dtype=np.float32), -1, 1))
        if te or tr: break
    if info.get("arrive_dest"):
        print(f"SEED {s} arrived"); continue
    p = np.array(v.position); own = v.lane_index
    net = env.unwrapped.current_map.road_network
    hits = []
    for f, tos in net.graph.items():
        for t_, lanes in tos.items():
            for i, ln in enumerate(lanes):
                lon, lat = ln.local_coordinates(p)
                if -1 <= lon <= ln.length + 1 and abs(lat) <= ln.width / 2 + 1.5:
                    hits.append((f, t_, i, round(float(lat), 1)))
    others = [h for h in hits if h[0][:2] != own[0][:2]]
    print(f"SEED {s} own {own} pos {np.round(p,1)} other-block lanes here: {others}", flush=True)
env.close()
