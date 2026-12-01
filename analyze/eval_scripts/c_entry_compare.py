"""Student vs IDM steering at the C entry, and an IDM takeover test.
MODEL=path SEEDS=166,180 TAKEOVER=1 python c_entry_compare.py
For each seed: the student drives; on the first C lane (lon <= 25 m) we also ask IDM what it would do.
With TAKEOVER=1 a second run lets IDM take over at the C entry (lon 0) to see if IDM's labels can save it."""
import sys, os
import torch
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from metadrive.policy.idm_policy import IDMPolicy
from env_utils import make_metadrive_env
seeds = [int(x) for x in os.environ["SEEDS"].split(",")]
m = PPO.load(os.environ["MODEL"], device="cpu"); TAKE = os.environ.get("TAKEOVER") == "1"
env = make_metadrive_env({"map": "XSSORC", "start_seed": min(seeds), "num_scenarios": max(seeds) - min(seeds) + 1, "height_scale": 1.0})
def c_entry(v):
    a, b = v.lane_index[0], v.lane_index[1]
    return b.startswith("6C") and not a.startswith("6C")
def run(s, takeover):
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent; idm = IDMPolicy(v, s); rows = []; lane = None; took = False
    for t in range(1000):
        st = float(m.predict(obs, deterministic=True)[0][0]); ia = np.clip(np.array(idm.act(), dtype=np.float32), -1, 1)
        if c_entry(v):
            lon, lat = v.lane.local_coordinates(v.position)
            if lane is None: lane = v.lane_index[2]
            if takeover: took = True
            if lon <= 25: rows.append((lon, lat, st, float(ia[0])))
        act = ia if took else m.predict(obs, deterministic=True)[0]
        obs, r, te, tr, info = env.step(act)
        if te or tr or v.lane_index[0].startswith("6C"): break  # stop after the first C lane
    ok = not (info.get("out_of_road") or info.get("crash_vehicle") or info.get("crash_sidewalk"))
    return lane, rows, ok
for s in seeds:
    lane, rows, ok = run(s, False)
    if not rows: print(f"SEED {s} never reached C"); continue
    d = np.array([abs(r[2] - r[3]) for r in rows])
    print(f"SEED {s} lane {lane} student {'PASS' if ok else 'FAIL'} first-C-lane | mean|student-idm| {d.mean():.3f} max {d.max():.3f} | max|lat| {max(abs(r[1]) for r in rows):.2f}", flush=True)
    for lon, lat, st, ia in rows[::3][:9]: print(f"    lon {lon:5.1f} lat {lat:+.2f} student {st:+.2f} idm {ia:+.2f}", flush=True)
    if TAKE:
        _, _, ok2 = run(s, True); print(f"    IDM takeover at C entry: {'PASS' if ok2 else 'FAIL'}", flush=True)
env.close()
