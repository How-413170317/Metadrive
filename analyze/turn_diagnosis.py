"""Check whether a model takes the correct turn at intersections.

Runs the model once per seed, compares the route's required turn
(left / right / straight) with the direction the car actually ended up
facing, and saves a first-person video for each seed.

Example:
    python -m analyze.turn_diagnosis --model-path models/ppo_metadrive.zip --map X
"""
import argparse
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# torch (via stable_baselines3) must load before metadrive on Windows,
# otherwise c10.dll fails to initialise (WinError 1114).
from stable_baselines3 import PPO

import cv2
import imageio
import numpy as np

from env_utils import get_final_status, make_metadrive_env


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _turn_name(delta):
    degrees = math.degrees(delta)
    if abs(degrees) < 30:
        return "straight"
    # MetaDrive uses a y-up frame: a positive heading change is a left turn.
    return "left" if degrees > 0 else "right"


def run_seed(model, seed, out_dir, map_name, max_steps):
    env = make_metadrive_env({"map": map_name, "start_seed": seed, "num_scenarios": 1})
    try:
        obs, info = env.reset()
        vehicle = env.unwrapped.agent
        start_heading = vehicle.heading_theta
        final_lane = vehicle.navigation.final_lane
        route_heading = final_lane.heading_theta_at(final_lane.length)
        route_turn = _turn_name(_wrap(route_heading - start_heading))

        frames = []
        total_reward = 0.0
        steps = 0
        for _ in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            steps += 1
            frame = np.transpose(obs["image"], (1, 2, 0))
            frame = (frame * 255).clip(0, 255).astype("uint8")
            frames.append(cv2.resize(frame, (336, 336), interpolation=cv2.INTER_NEAREST))
            if terminated or truncated:
                break

        car_turn = _turn_name(_wrap(vehicle.heading_theta - start_heading))
        video = out_dir / f"seed_{seed:02d}_{route_turn}.mp4"
        imageio.mimsave(video, frames, fps=30)
        return {
            "seed": seed,
            "route": route_turn,
            "car": car_turn,
            "completion": info.get("route_completion", 0.0) * 100,
            "steps": steps,
            "reward": total_reward,
            "status": get_final_status(info),
            "video": video.name,
        }
    finally:
        env.close()


def format_report(rows, model_path, map_name):
    lines = [
        "Turn Diagnosis",
        "=" * 48,
        f"Model : {model_path}",
        f"Map   : {map_name}",
        "",
        "seed | route    | car ended | match | completion | steps | reward  | status      | video",
    ]
    for r in rows:
        match = "yes" if r["route"] == r["car"] else "NO"
        lines.append(
            f"{r['seed']:>4} | {r['route']:<8} | {r['car']:<9} | {match:<5} | "
            f"{r['completion']:>9.1f}% | {r['steps']:>5} | {r['reward']:>7.1f} | "
            f"{r['status']:<11} | {r['video']}"
        )

    lines += ["", "Summary by route direction", "=" * 48]
    for direction in ("left", "straight", "right"):
        group = [r for r in rows if r["route"] == direction]
        if not group:
            continue
        correct = sum(r["route"] == r["car"] for r in group)
        arrived = sum(r["status"] == "arrive_dest" for r in group)
        mean_completion = sum(r["completion"] for r in group) / len(group)
        lines.append(
            f"{direction:<8}: {len(group):>2} seeds | correct turn {correct}/{len(group)} | "
            f"arrived {arrived}/{len(group)} | mean completion {mean_completion:.1f}%"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--map", dest="map_name", default="X")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 13)))
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument(
        "--out-dir",
        type=str,
        default="model_backup/turn_diagnosis",
        help="Folder for summary.txt and one video per seed.",
    )
    args = parser.parse_args()

    model_path = Path(args.model_path)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model = PPO.load(model_path, device="cpu")
    rows = [run_seed(model, s, out_dir, args.map_name, args.max_steps) for s in args.seeds]
    report = format_report(rows, model_path, args.map_name)
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved report and videos to: {out_dir}")


if __name__ == "__main__":
    main()
