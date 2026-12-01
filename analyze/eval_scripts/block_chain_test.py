import sys, os, collections
import torch, numpy as np
sys.path.insert(0, r"C:\Users\c0973\Desktop\Metadrive")
from env_utils import make_metadrive_env
from distill import make_teacher, BlockTeacher
spec = dict(x.split("=", 1) for x in os.environ["BT"].split(";"))
bt = BlockTeacher({k: make_teacher(v, "cpu") for k, v in spec.items()}, route_end_nav=os.environ.get("NAV", "1") != "0")
names = {id(t): k for k, t in bt.by_letter.items()}
a, b = map(int, os.environ["SEEDS"].split("-"))
H = os.environ.get("HEIGHT")
env = make_metadrive_env({"map": "XSSORC", "start_seed": a, "num_scenarios": b - a + 1, **({"height_scale": float(H)} if H else {})})
arr = 0; comp = 0; why = collections.Counter(); where = collections.Counter()
for s in range(a, b + 1):
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent; bt.start_episode(v); used = []
    for t in range(2500):
        tch = bt.current(); k = names[id(tch)]
        if not used or used[-1] != k: used.append(k)
        act = np.clip(bt.action(obs, v.speed_km_h), -1, 1)
        obs, r, te, tr, info = env.step(act)
        if te or tr: break
    ok = bool(info.get("arrive_dest")); arr += ok; comp += info.get("route_completion", 0)
    w = next((x for x in ("arrive_dest", "out_of_road", "crash_vehicle", "crash_sidewalk", "max_step") if info.get(x)), "?"); why[w] += 1
    if not ok: where[v.lane_index[1][:2]] += 1
    print(f"CHK seed {s} {'OK ' if ok else 'fail'} comp {info.get('route_completion',0):.2f} teachers {'>'.join(used)} end {v.lane_index[1]}", flush=True)
n = b - a + 1
print(f"CHK TOTAL arrive {arr}/{n} comp {100*comp/n:.0f}% {dict(why)} fail_block {dict(where)}", flush=True)
env.close()
