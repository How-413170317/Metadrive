import sys, os
import torch
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from metadrive.policy.idm_policy import IDMPolicy
from env_utils import make_metadrive_env
import distill
distill.PERTURB.update(letters={"C"}, prob=0.02, steps=(5, 10), mag=(0.15, 0.4))
np.random.seed(0)
env = make_metadrive_env({"map": "SC", "start_seed": 201, "num_scenarios": 1, "height_scale": 1.0})
obs, _ = env.reset(seed=201); v = env.unwrapped.agent; idm = IDMPolicy(v, 0); p = distill.Perturber(); hist = []
for t in range(1000):
    raw = np.clip(np.array(idm.act(), dtype=np.float32), -1, 1); act = p.apply(raw, v)
    lon, lat = v.lane.local_coordinates(v.position)
    hist.append(f"t{t} {v.lane_index} lon {lon:.1f}/{v.lane.length:.1f} lat {lat:+.2f} v {v.speed_km_h:.0f} idm {np.round(raw,2)} exec {np.round(act,2)} pert {p.left}")
    obs, r, te, tr, info = env.step(np.clip(act, -1, 1))
    if te or tr: break
print({k: info.get(k) for k in ("arrive_dest", "out_of_road", "crash_sidewalk", "route_completion")}, [k for k in ("on_yellow_continuous_line","on_white_continuous_line","crash_sidewalk") if getattr(v,k,False)])
for h in hist[-30::2]: print(h)
