"""Find solid lines of off-route lanes that lie inside route lanes (MetaDrive map bug).
SEEDS=1-100 MAP=XSSORC python phantom_lines.py  ->  per seed: blocked lanes per route road"""
import sys, os, collections
import torch
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def find_blocked(env):
    """Call after env.reset(). Returns ({road: blocked lane ids}, [roads with every lane blocked], road network)."""
    ag = env.unwrapped.agent
    net = env.unwrapped.current_map.road_network
    ck = ag.navigation.checkpoints
    route = {(ck[i], ck[i + 1]) for i in range(len(ck) - 1)}
    route_lanes = [((f, t), i, ln) for (f, t) in route for i, ln in enumerate(net.graph[f][t])]
    blocked = {}  # road -> set of lane ids crossed by a foreign solid line
    for f, tos in net.graph.items():
        for t, lanes in tos.items():
            if (f, t) in route: continue
            for ln in lanes:
                for side, lt in enumerate(ln.line_types):
                    if "SOLID" not in str(lt): continue
                    off = (-1 if side == 0 else 1) * ln.width / 2
                    for lon in np.linspace(0, ln.length, max(2, int(ln.length / 0.5))):
                        p = ln.position(lon, off)
                        for road, i, rl in route_lanes:
                            rlon, rlat = rl.local_coordinates(p)
                            if 0.5 < rlon < rl.length - 0.5 and abs(rlat) < rl.width / 2 - 0.3:
                                blocked.setdefault(road, set()).add(i)
    full = [r for r in blocked if len(blocked[r]) == len(net.graph[r[0]][r[1]])]
    return blocked, full, net


def main():
    from env_utils import make_metadrive_env
    a, b = map(int, os.environ["SEEDS"].split("-"))
    env = make_metadrive_env({"map": os.environ.get("MAP", "XSSORC"), "start_seed": a, "num_scenarios": b - a + 1, "height_scale": 1.0})
    summary = collections.Counter()
    for s in range(a, b + 1):
        env.reset(seed=s)
        blocked, full, net = find_blocked(env)
        desc = "; ".join(f"{r[0]}->{r[1]} lanes {sorted(blocked[r])}/{len(net.graph[r[0]][r[1]])}" for r in sorted(blocked))
        summary["seeds_with_phantom"] += bool(blocked); summary["seeds_fully_blocked"] += bool(full)
        print(f"SEED {s} {'FULL' if full else ('PART' if blocked else 'OK')} {desc}", flush=True)
    print("SUMMARY", dict(summary), flush=True)
    env.close()


if __name__ == "__main__":
    main()
