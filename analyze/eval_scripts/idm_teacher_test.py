"""Drive with MetaDrive's IDMPolicy as a teacher through our action wrappers: MAP=XSSORC SEEDS=51-70 HEIGHT=1"""
import os, sys, collections
import torch, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from metadrive.policy.idm_policy import IDMPolicy
from env_utils import make_metadrive_env
MAP = os.environ["MAP"]; a, b = map(int, os.environ["SEEDS"].split("-")); H = os.environ.get("HEIGHT")
env = make_metadrive_env({"map": MAP, "start_seed": a, "num_scenarios": b - a + 1, **({"height_scale": float(H)} if H else {})})
arr = 0; comp = 0; why = collections.Counter(); where = collections.Counter()
for s in range(a, b + 1):
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent
    idm = IDMPolicy(v, s)
    for t in range(2000):
        act = np.clip(np.array(idm.act(), dtype=np.float32), -1, 1)
        obs, r, te, tr, info = env.step(act)
        if te or tr: break
    ok = bool(info.get("arrive_dest")); arr += ok; comp += info.get("route_completion", 0)
    why[next((x for x in ("arrive_dest", "out_of_road", "crash_vehicle", "crash_sidewalk", "max_step") if info.get(x)), "?")] += 1
    if not ok: where[v.lane_index[1][:2]] += 1
n = b - a + 1
print(f"CHK IDM-teacher {MAP} {a}-{b}: arrive {arr}/{n} comp {100*comp/n:.0f}% {dict(why)} fail_block {dict(where)}", flush=True)
env.close()
