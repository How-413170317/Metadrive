"""Evaluate a driver on several maps (e.g. intersection combinations), flat terrain, no traffic.
DRIVER=model.zip|idm_look1 MAPS=XX,XT SEEDS=501-510 [CHECK=1] python combo_eval.py
CHECK=1 also marks seeds whose route is fully crossed by a foreign solid line (FULL in phantom_lines.py).
Without CHECK no seed is excluded, so "solvable" equals "all"."""
import sys, os, re, collections
import torch  # must be imported before metadrive on Windows
import numpy as np
from stable_baselines3 import PPO
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from env_utils import make_metadrive_env
from idm_lookahead import LookaheadIDM
from phantom_lines import find_blocked


def main():
    driver = os.environ["DRIVER"]
    maps = os.environ["MAPS"].split(",")
    a, b = map(int, os.environ["SEEDS"].split("-"))
    check = os.environ.get("CHECK") == "1"
    idm = re.fullmatch(r"idm_look([0-9.]+)", driver)
    model = None if idm else PPO.load(driver, device="cpu")
    total = collections.Counter()
    for m in maps:
        c = collections.Counter(); why = collections.Counter(); where = collections.Counter()
        comp = 0.0; longest = 0
        env = make_metadrive_env({"map": m, "start_seed": a, "num_scenarios": b - a + 1,
                                  "height_scale": 1.0, "traffic_density": 0.0})
        try:
            for s in range(a, b + 1):
                obs, _ = env.reset(seed=s)
                v = env.unwrapped.agent
                full = bool(find_blocked(env)[1]) if check else False
                policy = LookaheadIDM(v, 0, look=float(idm.group(1))) if idm else None
                info = {}
                for t in range(1000):
                    if policy:
                        act = np.clip(np.array(policy.act(), dtype=np.float32), -1, 1)
                    else:
                        act, _ = model.predict(obs, deterministic=True)
                    obs, _, te, tr, info = env.step(act)
                    if te or tr:
                        break
                ok = bool(info.get("arrive_dest"))
                rc = float(info.get("route_completion", 0.0))
                reason = "" if ok else ("crash" if info.get("crash") else
                                        "out_of_road" if info.get("out_of_road") else "timeout")
                c["n"] += 1; c["ok"] += ok; comp += rc; longest = max(longest, t + 1)
                if not full:
                    c["solv"] += 1; c["solv_ok"] += ok
                    if not ok:
                        why[reason] += 1; where[v.lane_index[1][:2]] += 1
                elif ok:
                    c["full_but_ok"] += 1
                print(f"SEED {m} {s} {'ARRIVE' if ok else 'FAIL'} {'FULL' if full else 'OPEN' if check else '?'}"
                      f" comp {rc:.2f} steps {t + 1} {reason} @{v.lane_index[0]} to {v.lane_index[1]}", flush=True)
        finally:
            env.close()
        total.update(c)
        print(f"MAP {m}: all {c['ok']}/{c['n']} comp {100 * comp / c['n']:.0f}% | solvable {c['solv_ok']}/{c['solv']}"
              f" | FULL but arrived {c['full_but_ok']} | fail_block {dict(where)} why {dict(why)}"
              f" | max steps {longest}", flush=True)
    print(f"TOTAL {os.path.basename(driver)}: all {total['ok']}/{total['n']}"
          f" | solvable {total['solv_ok']}/{total['solv']} | FULL but arrived {total['full_but_ok']}", flush=True)


if __name__ == "__main__":
    main()
