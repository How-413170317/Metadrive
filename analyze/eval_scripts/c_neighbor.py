"""Are other road blocks close to the C entry (visible in camera)? SEEDS=166,175 python c_neighbor.py
For C lane 0 (5R0_1_->6C0_0_) points lon 0..30 m: nearest point of any lane NOT in 5R/6C, plus global heading."""
import sys, os
import torch
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from env_utils import make_metadrive_env
seeds = [int(x) for x in os.environ["SEEDS"].split(",")]
env = make_metadrive_env({"map": "XSSORC", "start_seed": min(seeds), "num_scenarios": max(seeds) - min(seeds) + 1, "height_scale": 1.0})
for s in seeds:
    env.reset(seed=s); net = env.unwrapped.current_map.road_network
    c = net.graph["5R0_1_"]["6C0_0_"][0]
    pts = [np.array(c.position(l, 0)) for l in np.arange(0, 31, 5)]
    best = {}
    for f, tos in net.graph.items():
        if f[:2] in ("5R", "6C") or f[0] in ">-": continue
        for t_, lanes in tos.items():
            for ln in lanes:
                for l in np.arange(0, ln.length, 2):
                    q = np.array(ln.position(l, 0))
                    for i, p in enumerate(pts):
                        # vector from p forward along heading: only count things in front (camera view)
                        h = c.heading_theta_at(i * 5); fwd = np.array([np.cos(h), np.sin(h)]); d = q - p
                        if d @ fwd < 0: continue
                        dist = float(np.linalg.norm(d))
                        if dist < best.get(f[:2], (999,))[0]: best[f[:2]] = (round(dist, 1), i * 5)
    near = sorted(best.items(), key=lambda kv: kv[1][0])[:3]
    print(f"SEED {s} C-heading {np.degrees(c.heading_theta_at(0)):+.0f}deg nearest other blocks ahead (dist m, at C lon): {near}", flush=True)
env.close()
