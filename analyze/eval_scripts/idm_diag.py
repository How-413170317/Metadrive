"""Why does IDM leave the road? MAP=XSSORC SEEDS=51-100 HEIGHT=1 python idm_diag.py"""
import sys, os, collections
import torch
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from metadrive.policy.idm_policy import IDMPolicy
from env_utils import make_metadrive_env
MAP = os.environ["MAP"]; a, b = map(int, os.environ["SEEDS"].split("-")); H = os.environ.get("HEIGHT")
env = make_metadrive_env({"map": MAP, "start_seed": a, "num_scenarios": b - a + 1, **({"height_scale": float(H)} if H else {})})
print("CFG on_continuous_line_done", env.unwrapped.config.get("on_continuous_line_done"),
      "out_of_route_done", env.unwrapped.config.get("out_of_route_done"), flush=True)
cause = collections.Counter()
for s in range(a, b + 1):
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent
    idm = IDMPolicy(v, s); hist = []
    for t in range(1000):
        raw = np.array(idm.act(), dtype=np.float32)
        lane = v.lane; lon, lat = lane.local_coordinates(v.position)
        hist.append((t, v.lane_index, round(v.speed_km_h), round(float(raw[0]), 2), round(float(raw[1]), 2),
                     round(float(lat), 2), round(float(lane.width), 2)))
        obs, r, te, tr, info = env.step(np.clip(raw, -1, 1))
        if te or tr: break
    if info.get("arrive_dest"): continue
    flags = {k: bool(getattr(v, k, False)) for k in ("crash_sidewalk", "on_yellow_continuous_line", "on_white_continuous_line", "on_broken_line", "crash_vehicle", "crash_object")}
    flags["out_of_drivable"] = not v.navigation.current_lane.point_on_lane(v.position) if hasattr(v.navigation.current_lane, "point_on_lane") else None
    key = tuple(k for k, x in flags.items() if x) or ("none",)
    cause[(v.lane_index[1][:2],) + key] += 1
    print(f"FAIL seed {s} comp {info.get('route_completion', 0):.2f} flags {key} idm_target_lane {getattr(idm, 'routing_target_lane', None) and idm.routing_target_lane.index}", flush=True)
    for h in hist[-12::3]:
        print("   ", h, flush=True)
print("CAUSE", dict(cause), flush=True)
env.close()
