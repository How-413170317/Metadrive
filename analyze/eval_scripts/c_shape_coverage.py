"""C curve shapes: training (SC 201-280, XSSORC train seeds) vs test seeds. python c_shape_coverage.py"""
import sys, os
import torch
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from env_utils import make_metadrive_env
def geo(env, seed, f, t):
    env.reset(seed=seed); net = env.unwrapped.current_map.road_network
    out = []
    for k in (f, t):
        pass
    ln = net.graph[f][t][0]; nxt = list(net.graph[t].keys())[0]; ln2 = net.graph[t][nxt][0]
    r = []
    for l in (ln, ln2):
        d = (l.heading_theta_at(l.length) - l.heading_theta_at(0) + np.pi) % (2 * np.pi) - np.pi
        r.append((round(l.length), round(np.degrees(d)), round(l.length / abs(d)) if abs(d) > 1e-3 else 0))
    return r, len(net.graph[f][t])
def run(mapname, seeds, f, t, tag):
    env = make_metadrive_env({"map": mapname, "start_seed": min(seeds), "num_scenarios": max(seeds) - min(seeds) + 1, "height_scale": 1.0})
    for s in seeds:
        r, n = geo(env, s, f, t)
        print(f"{tag} {s} lanes {n} seg1 len/turn/R {r[0]} seg2 {r[1]}", flush=True)
    env.close()
which = sys.argv[1]
if which == "SC": run("SC", list(range(201, 281)), "1S0_0_", "2C0_0_", "SC")
else: run("XSSORC", [int(x) for x in sys.argv[2].split(",")], "5R0_1_", "6C0_0_", which)
