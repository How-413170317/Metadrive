import sys
import torch
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, r"C:\Users\c0973\Desktop\Metadrive")
from env_utils import make_metadrive_env
m = PPO.load(r"C:\Users\c0973\Desktop\Metadrive\models_backup\ppo_distill_X_round3.zip", device="cpu")
for MAP, s in [("SX", 1), ("SX", 3), ("X", 1)]:
    env = make_metadrive_env({"map": MAP, "start_seed": s, "num_scenarios": 1})
    obs, _ = env.reset(); v = env.unwrapped.agent; nav = v.navigation
    fl = nav.final_lane
    print(f"CHK {MAP} seed {s} final lane {fl.index} len {fl.length:.0f} route_len {nav.total_length if hasattr(nav,'total_length') else '?'}", flush=True)
    lanes = []; 
    for t in range(1000):
        a, _ = m.predict(obs, deterministic=True); a = np.array(a, dtype=float)
        if v.speed_km_h > 40: a[1] = -0.5
        obs, r, te, tr, info = env.step(a)
        li = v.lane_index
        if not lanes or lanes[-1][0] != li: lanes.append((li, t, round(v.speed_km_h), round(info.get('route_completion',0),2)))
        if te or tr: break
    keys = [k for k in ("arrive_dest","out_of_road","crash_vehicle","crash_object","crash_sidewalk","max_step") if info.get(k)]
    print(f"CHK  end t {t} {keys} comp {info.get('route_completion',0):.2f} pos {[round(x,1) for x in v.position]} lat {fl.local_coordinates(v.position)}", flush=True)
    print("CHK  lanes", lanes[-6:], flush=True)
    env.close()
