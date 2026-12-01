import sys
import torch
from stable_baselines3 import PPO
sys.path.insert(0, r"C:\Users\c0973\Desktop\Metadrive")
from env_utils import make_metadrive_env
from distill import route_direction
m = PPO.load(r"C:\Users\c0973\Desktop\Metadrive\models_backup\ppo_distill_X_round3.zip", device="cpu")
env = make_metadrive_env({"map": "SX", "start_seed": 1, "num_scenarios": 10})
for s in [1, 2, 5, 3]:
    obs, _ = env.reset(seed=s); d = route_direction(env); v = env.unwrapped.agent; nav = v.navigation
    print("CHK seed", s, d, "route", nav.checkpoints, "final", nav.final_lane.index if hasattr(nav.final_lane,'index') else None, flush=True)
    lanes = []
    for t in range(1000):
        act, _ = m.predict(obs, deterministic=True)
        obs, r, te, tr, info = env.step(act)
        li = v.lane_index
        if not lanes or lanes[-1][0] != li: lanes.append((li, t, round(v.speed_km_h)))
        if te or tr: break
    keys = [k for k in ("arrive_dest","out_of_road","crash_vehicle","crash_object","crash_building","max_step","crash_sidewalk") if info.get(k)]
    print("CHK  end t", t, keys, "comp", round(info.get("route_completion",0),2), "v", round(v.speed_km_h), "pos", [round(x,1) for x in v.position], flush=True)
    print("CHK  lanes", lanes, flush=True)
env.close()
