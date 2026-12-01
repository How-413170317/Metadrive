import torch, numpy as np, sys
sys.path.insert(0, r"C:\Users\c0973\Desktop\Metadrive")
from env_utils import make_metadrive_env
env = make_metadrive_env({"map": "XSSORC", "start_seed": 151, "num_scenarios": 10, "height_scale": 1.0})
rng = np.random.default_rng(0); acts = np.stack([np.full(300, 0.05), np.full(300, 0.5)], 1) + rng.normal(0, 0.1, (300, 2))
out = []
for k in range(2):
    obs, _ = env.reset(seed=151); v = env.unwrapped.agent; p = [obs["image"].sum()]
    for a in acts:
        obs, *_ = env.step(np.clip(a, -1, 1)); p.append(v.position[0]); p.append(v.position[1])
    out.append(np.array(p))
np.save(sys.argv[1], np.stack(out))
env.close()
