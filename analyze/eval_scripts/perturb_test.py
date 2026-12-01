"""Check --perturb settings: IDM drives with recovery perturbations; how far does the car get pushed
off the lane centre in the perturbed blocks, and does IDM still arrive?
MAP=SC SEEDS=201-210 PERTURB=C:0.02:5-10:0.15-0.4 python perturb_test.py"""
import sys, os
import torch
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from metadrive.policy.idm_policy import IDMPolicy
from env_utils import make_metadrive_env
import distill
letters, prob, steps, mag = os.environ["PERTURB"].split(":")
distill.PERTURB.update(letters=set(letters), prob=float(prob), steps=tuple(int(x) for x in steps.split("-")),
                       mag=tuple(float(x) for x in mag.split("-")))
a, b = map(int, os.environ["SEEDS"].split("-")); mp = os.environ.get("MAP", "SC")
from xssorc_eval_blocked import BLOCKED
np.random.seed(0)
env = make_metadrive_env({"map": mp, "start_seed": a, "num_scenarios": b - a + 1, "height_scale": 1.0})
arr = 0; n = 0; lats = []
for s in range(a, b + 1):
    if mp == "XSSORC" and s in BLOCKED: continue
    obs, _ = env.reset(seed=s); v = env.unwrapped.agent; idm = IDMPolicy(v, 0); p = distill.Perturber(); mx = 0.0
    for t in range(1000):
        act = p.apply(np.clip(np.array(idm.act(), dtype=np.float32), -1, 1), v)
        if distill.in_perturb_block(v): mx = max(mx, abs(v.lane.local_coordinates(v.position)[1]))
        obs, r, te, tr, info = env.step(np.clip(act, -1, 1))
        if te or tr: break
    ok = bool(info.get("arrive_dest")); arr += ok; n += 1; lats.append(mx)
    print(f"SEED {s} {'ARRIVE' if ok else 'FAIL'} events {p.events} max|lat| in block {mx:.2f}", flush=True)
print(f"TOTAL arrive {arr}/{n}  max|lat| mean {np.mean(lats):.2f} median {np.median(lats):.2f}", flush=True)
env.close()
