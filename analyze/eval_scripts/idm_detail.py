"""Step-by-step last moments of IDM: SEEDS=59,65,78 MAP=XSSORC HEIGHT=1"""
import sys, os
import torch
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from metadrive.policy.idm_policy import IDMPolicy
from env_utils import make_metadrive_env
seeds = [int(x) for x in os.environ["SEEDS"].split(",")]
env = make_metadrive_env({"map": os.environ["MAP"], "start_seed": min(seeds), "num_scenarios": max(seeds) - min(seeds) + 1, "height_scale": 1.0})
for s in seeds:
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent; idm = IDMPolicy(v, s); hist = []
    for t in range(1000):
        raw = np.array(idm.act(), dtype=np.float32)
        lane = v.lane; lon, lat = lane.local_coordinates(v.position)
        heading = np.degrees(v.heading_theta - lane.heading_theta_at(lon))
        heading = (heading + 180) % 360 - 180
        nlanes = len(v.navigation.current_ref_lanes)
        hist.append(f"t{t} lane {v.lane_index} lon {lon:.1f}/{lane.length:.1f} lat {lat:+.2f} head {heading:+.0f} v {v.speed_km_h:.0f} steer {raw[0]:+.2f} thr {raw[1]:+.2f} reflanes {nlanes} line_types {[str(x) for x in lane.line_types]}")
        obs, r, te, tr, info = env.step(np.clip(raw, -1, 1))
        if te or tr: break
    print(f"=== seed {s} arrive {info.get('arrive_dest')}", flush=True)
    for h in hist[-8:]: print("  ", h, flush=True)
env.close()
