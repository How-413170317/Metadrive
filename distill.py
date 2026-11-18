"""Merge several teacher policies into one student by imitation (DAgger-style behaviour cloning).

Each scenario seed is labelled by its route direction at the first intersection (left / right /
straight). Every step is labelled with the action of the teacher assigned to that direction, and
the student is trained to output the same action. Round 0 lets the teachers drive; later rounds
let the student drive so it also learns how to recover from its own mistakes.

Example:
    python distill.py --teacher left=models_backup/ppo_scratch_X_902k.zip ^
                      --teacher default=models/ppo_right_only.zip ^
                      --output models/ppo_distill_X.zip
"""
import argparse
import math
from pathlib import Path

import torch  # must be imported before metadrive on Windows
import numpy as np
from stable_baselines3 import PPO

from config import CHECKPOINT_DIR
from env_utils import make_metadrive_env
from model_metadata import save_model_metadata, saved_model_path
from training_device import select_training_device

PROJECT_ROOT = Path(__file__).resolve().parent
DIRECTIONS = ("left", "straight", "right")


def resolve(path_value):
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def route_direction(env):
    agent = env.unwrapped.agent
    final_lane = agent.navigation.final_lane
    delta = math.degrees(final_lane.heading_theta_at(final_lane.length) - agent.heading_theta)
    delta = (delta + 180) % 360 - 180
    if delta > 30:
        return "left"
    if delta < -30:
        return "right"
    return "straight"


def teacher_action(model, obs):
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        mean = model.policy.get_distribution(obs_tensor).distribution.mean
    return mean.cpu().numpy()[0]


def run_round(env, student, teachers, seeds, student_drives, noise, max_steps, buffers, whole_map=None):
    stats = {}  # label -> [arrived, episodes]
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        # whole_map: one teacher drives every route on this map (no direction split).
        direction = whole_map or route_direction(env)
        stats.setdefault(direction, [0, 0])
        teacher = teachers.get(direction, teachers["default"])
        for _ in range(max_steps):
            label = np.clip(teacher_action(teacher, obs), -1.0, 1.0)
            buffers["image"].append(np.round(obs["image"] * 255).astype(np.uint8))
            buffers["state"].append(obs["state"].astype(np.float32))
            buffers["action"].append(label.astype(np.float32))

            if student_drives:
                action, _ = student.predict(obs, deterministic=True)
            else:
                action = label
            if noise > 0:
                action = action + np.random.normal(0.0, noise, size=action.shape)
            obs, _, terminated, truncated, info = env.step(np.clip(action, -1.0, 1.0))
            if terminated or truncated:
                break
        stats[direction][0] += int(bool(info.get("arrive_dest")))
        stats[direction][1] += 1
    return stats


def train_student(student, buffers, epochs, batch_size, lr, device):
    images = np.stack(buffers["image"])
    states = np.stack(buffers["state"])
    actions = np.stack(buffers["action"])
    optimizer = torch.optim.Adam(student.policy.parameters(), lr=lr)
    student.policy.set_training_mode(True)
    n = len(actions)
    for epoch in range(epochs):
        order = np.random.permutation(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            obs = {
                "image": torch.as_tensor(images[idx], device=device).float() / 255.0,
                "state": torch.as_tensor(states[idx], device=device),
            }
            target = torch.as_tensor(actions[idx], device=device)
            mean = student.policy.get_distribution(obs).distribution.mean
            loss = torch.nn.functional.mse_loss(mean, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.policy.parameters(), 0.5)
            optimizer.step()
            total += loss.item() * len(idx)
        print(f"  epoch {epoch + 1}/{epochs}: action MSE {total / n:.5f}", flush=True)
    student.policy.set_training_mode(False)


def format_stats(stats):
    return " | ".join(f"{d} {a}/{n}" for d, (a, n) in stats.items() if n)


def run_tasks(tasks, student, student_drives, noise, max_steps, buffers):
    """Run every (map, seeds, teachers, whole_map) task; one env at a time (one engine per process)."""
    all_stats = {}
    for map_name, seeds, teachers, whole_map in tasks:
        env = make_metadrive_env({"map": map_name, "start_seed": min(seeds),
                                  "num_scenarios": max(seeds) - min(seeds) + 1})
        try:
            stats = run_round(env, student, teachers, seeds, student_drives, noise, max_steps, buffers, whole_map)
        finally:
            env.close()
        for k, (a, n) in stats.items():
            all_stats[k] = [all_stats.get(k, [0, 0])[0] + a, all_stats.get(k, [0, 0])[1] + n]
    return all_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", action="append", required=True,
                        help="DIRECTION=PATH, where DIRECTION is left, straight, right or default. "
                             "'default' is required and covers directions without their own teacher.")
    parser.add_argument("--init", help="Model the student starts from (default: the 'default' teacher).")
    parser.add_argument("--output", required=True, help="Where to save the student model.")
    parser.add_argument("--map", default="X")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 51)))
    parser.add_argument("--rounds", type=int, default=4, help="Rounds where the student drives (after round 0).")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--noise", type=float, default=0.2,
                        help="Action noise in the extra noisy teacher round, to show recovery states.")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--extra-map", action="append", default=[],
                        help="MAP=PATH: also distil this whole map (e.g. XSSORC=models/x.zip) from one teacher.")
    parser.add_argument("--extra-seeds", type=int, nargs="+", default=list(range(1, 21)))
    args = parser.parse_args()

    teacher_paths = {}
    for item in args.teacher:
        direction, _, path = item.partition("=")
        if direction not in (*DIRECTIONS, "default") or not path:
            parser.error(f"Bad --teacher value: {item}")
        teacher_paths[direction] = resolve(path)
    if "default" not in teacher_paths:
        parser.error("A 'default' teacher is required.")

    device = select_training_device()
    print(f"Using device: {device}")
    teachers = {d: PPO.load(p, device=device) for d, p in teacher_paths.items()}
    for d, p in teacher_paths.items():
        print(f"Teacher {d:8s}: {p}")

    init_path = resolve(args.init) if args.init else teacher_paths["default"]
    student = PPO.load(init_path, device=device)
    print(f"Student starts from: {init_path}")

    output = saved_model_path(resolve(args.output))
    output.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(exist_ok=True)

    tasks = [(args.map, args.seeds, teachers, None)]
    for item in args.extra_map:
        map_name, _, path = item.partition("=")
        if not path:
            parser.error(f"Bad --extra-map value: {item}")
        print(f"Extra map {map_name}: teacher {resolve(path)}")
        tasks.append((map_name, args.extra_seeds, {"default": PPO.load(resolve(path), device=device),
                                                   map_name: PPO.load(resolve(path), device=device)}, map_name))
    buffers = {"image": [], "state": [], "action": []}
    try:
        print("\n== Round 0: teachers drive (clean + noisy)", flush=True)
        stats = run_tasks(tasks, student, False, 0.0, args.max_steps, buffers)
        print(f"  teachers: {format_stats(stats)}")
        run_tasks(tasks, student, False, args.noise, args.max_steps, buffers)
        print(f"  samples: {len(buffers['action'])}", flush=True)
        train_student(student, buffers, args.epochs, args.batch_size, args.learning_rate, device)

        for rnd in range(1, args.rounds + 1):
            print(f"\n== Round {rnd}: student drives, teachers label", flush=True)
            stats = run_tasks(tasks, student, True, 0.0, args.max_steps, buffers)
            print(f"  student (before this round's training): {format_stats(stats)}")
            print(f"  samples: {len(buffers['action'])}", flush=True)
            train_student(student, buffers, args.epochs, args.batch_size, args.learning_rate, device)
            checkpoint = CHECKPOINT_DIR / f"{output.stem}_round{rnd}.zip"
            student.save(checkpoint)
            print(f"  saved {checkpoint}", flush=True)

        print("\n== Final check: student drives", flush=True)
        stats = run_tasks(tasks, student, True, 0.0, args.max_steps, {"image": [], "state": [], "action": []})
        print(f"  student: {format_stats(stats)}")
    finally:
        pass

    student.metadrive_map = args.map
    student.save(output)
    save_model_metadata(output, map=args.map)
    print(f"\nSaved student model to {output}")


if __name__ == "__main__":
    main()
