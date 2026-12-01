import torch, numpy as np, sys
sys.path.insert(0, r"C:\Users\c0973\Desktop\Metadrive")
from env_utils import make_metadrive_env
env = make_metadrive_env({"map": "XSSORC", "start_seed": 151, "num_scenarios": 1, "height_scale": 1.0})
obs, _ = env.reset(seed=151); ims = [obs["image"].copy()]
for t in range(60):
    obs, *_ = env.step(np.array([0.0, 0.5])); ims.append(obs["image"].copy())
np.save(sys.argv[1], np.stack(ims)); env.close()
