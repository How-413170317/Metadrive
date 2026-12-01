"""Why does the model fail on the original terrain: the image, the state, or the physics?

The car always drives on the ORIGINAL terrain. A second, synced env (distill.StudentEnv) is flat
(height_scale=1) and gets the same actions. MODE picks which env each model input comes from:
  orig        image original, state original   (control)
  flat_img    image flat,     state original   (main test)
  flat_state  image original, state flat       (reverse control)
If the two cars drift more than StudentEnv.SYNC_TOLERANCE_M apart, or only one env ends, the swapped
input no longer matches the car, so the episode is reported as DESYNC (neither success nor failure).

MODEL=path MODE=flat_img SEEDS=51,52 [SNAP=dir] python terrain_swap_eval.py
Uses 2 MetaDrive engines, so do not run anything else next to it.
"""
import sys, os, collections
import torch  # must be imported before metadrive on Windows
import numpy as np
from stable_baselines3 import PPO
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from env_utils import make_metadrive_env
from distill import StudentEnv

MODES = ("orig", "flat_img", "flat_state")


def main():
    mode = os.environ["MODE"]
    assert mode in MODES, mode
    seeds = [int(x) for x in os.environ["SEEDS"].split(",")]
    snap = os.environ.get("SNAP")
    model = PPO.load(os.environ["MODEL"], device="cpu")
    config = {"map": "XSSORC", "start_seed": min(seeds), "num_scenarios": max(seeds) - min(seeds) + 1}
    flat_env = StudentEnv({**config, "height_scale": 1.0})
    env = make_metadrive_env(config)
    count = collections.Counter(); why = collections.Counter(); where = collections.Counter()
    fails = []; desyncs = []; all_gap = all_dstate = 0.0; img_diffs = []
    try:
        for s in seeds:
            obs, _ = env.reset(seed=s)
            flat = flat_env.reset(s)
            v = env.unwrapped.agent
            gap = dstate = 0.0
            synced = flat_env.check_sync(v.position)
            info = {}
            for t in range(1000):
                if not synced:
                    break
                gap = max(gap, float(np.linalg.norm(flat_env.position - np.array(v.position))))
                dstate = max(dstate, float(np.abs(obs["state"] - flat["state"]).max()))
                img_diffs.append(float(np.abs(obs["image"] - flat["image"]).mean()))
                if snap and t in (0, 100, 200):
                    os.makedirs(snap, exist_ok=True)
                    np.savez(os.path.join(snap, f"seed{s}_t{t}.npz"), orig=obs["image"], flat=flat["image"])
                seen = {"image": flat["image"] if mode == "flat_img" else obs["image"],
                        "state": flat["state"] if mode == "flat_state" else obs["state"]}
                act, _ = model.predict(seen, deterministic=True)
                obs, _, te, tr, info = env.step(act)
                flat, flat_done = flat_env.step(act)
                synced = flat_env.check_sync(v.position) and flat_done == bool(te or tr)
                if te or tr or flat_done:
                    break
            all_gap = max(all_gap, gap); all_dstate = max(all_dstate, dstate)
            if not synced:
                out = "DESYNC"; desyncs.append(s)
                gap = max(gap, float(np.linalg.norm(flat_env.position - np.array(v.position))))
            elif info.get("arrive_dest"):
                out = "ARRIVE"
            else:
                out = "FAIL"; fails.append(s); where[v.lane_index[1][:2]] += 1
                why["crash" if info.get("crash") else "out_of_road" if info.get("out_of_road") else "timeout"] += 1
            count[out] += 1
            print(f"SEED {s} {mode} {out} @{v.lane_index[0]} steps {t + 1} comp {info.get('route_completion', 0):.2f}"
                  f" max_gap {gap:.4f} m max_dstate {dstate:.5f}", flush=True)
    finally:
        env.close()
        flat_env.close()
    print(f"TOTAL {mode}: arrive {count['ARRIVE']}/{len(seeds)} fail {count['FAIL']} desync {count['DESYNC']} {desyncs}"
          f" | fail_block {dict(where)} why {dict(why)} fails {fails}"
          f" | synced max_gap {all_gap:.4f} m max_dstate {all_dstate:.5f}"
          f" mean |image diff| {np.mean(img_diffs) if img_diffs else float('nan'):.3f}", flush=True)


if __name__ == "__main__":  # StudentEnv uses the spawn start method
    main()
