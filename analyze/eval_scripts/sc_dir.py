import sys, math
import torch
sys.path.insert(0, r"C:\Users\c0973\Desktop\Metadrive")
from env_utils import make_metadrive_env
out = []
for seed in range(1, 101):
    env = make_metadrive_env({"map": "SC", "start_seed": seed, "num_scenarios": 1})
    env.reset(); net = env.unwrapped.current_map.road_network
    c = net.get_lane(("1S0_0_", "2C0_0_", 0))
    d = math.degrees(c.heading_theta_at(c.length) - c.heading_theta_at(0)); d = (d + 180) % 360 - 180
    out.append(f"{seed}:{'L' if d > 0 else 'R'}{abs(d):.0f}")
    env.close()
print("CHK", " ".join(out))
