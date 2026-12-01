"""Why does a model (or IDM) fail a seed? MODEL=path|idm SEEDS=166,177 HEIGHT=1 python seed_diag.py"""
import sys, os
import torch
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from metadrive.policy.idm_policy import IDMPolicy
from env_utils import make_metadrive_env
seeds = [int(x) for x in os.environ["SEEDS"].split(",")]; M = os.environ["MODEL"]
m = None if M == "idm" else PPO.load(M, device="cpu")
env = make_metadrive_env({"map": "XSSORC", "start_seed": min(seeds), "num_scenarios": max(seeds) - min(seeds) + 1, "height_scale": float(os.environ.get("HEIGHT", "1"))})
for s in seeds:
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent; idm = IDMPolicy(v, s) if m is None else None; hist = []
    for t in range(1000):
        act = np.clip(np.array(idm.act(), dtype=np.float32), -1, 1) if m is None else m.predict(obs, deterministic=True)[0]
        ln = v.lane; lon, lat = ln.local_coordinates(v.position)
        head = (np.degrees(v.heading_theta - ln.heading_theta_at(lon)) + 180) % 360 - 180
        hist.append(f"t{t} {v.lane_index} lon {lon:.1f}/{ln.length:.1f} lat {lat:+.2f} head {head:+.0f} v {v.speed_km_h:.0f} act {np.round(act, 2)}")
        obs, r, te, tr, info = env.step(act)
        if te or tr: break
    flags = [k for k in ("arrive_dest", "out_of_road", "crash_sidewalk", "max_step") if info.get(k)]
    vf = [k for k in ("crash_sidewalk", "on_yellow_continuous_line", "on_white_continuous_line", "on_broken_line") if getattr(v, k, False)]
    print(f"=== seed {s} {os.path.basename(M)} steps {t} comp {info.get('route_completion', 0):.2f} {flags} vehicle {vf} contacts {v.contact_results}", flush=True)
    print("    route", v.navigation.checkpoints, flush=True)
    for h in hist[-40::5]: print("   ", h, flush=True)
env.close()
