"""Merge several teacher policies into one student by imitation (DAgger-style behaviour cloning).

Each scenario seed is labelled by its route direction at the first intersection (left / right /
straight). Every step is labelled with the action of the teacher assigned to that direction, and
the student is trained to output the same action. Round 0 lets the teachers drive; later rounds
let the student drive so it also learns how to recover from its own mistakes.

Example:
    python distill.py --teacher left=models_backup/ppo_scratch_X_902k.zip ^
                      --teacher default=models/ppo_right_only.zip ^
                      --output models/ppo_distill_X.zip

With --block-teacher (e.g. on XSSORC) the teacher is instead picked by the block the car is in:
    python distill.py --map XSSORC --block-teacher X=models_backup/x.zip --block-teacher O=... ^
                      --output models/ppo_distill_XSSORC.zip
"""
import argparse
import math
import multiprocessing as mp
import os
import re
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


CAP_BRAKE = -0.5  # throttle label used when a speed-capped teacher is above its cap


class Teacher:
    """A teacher policy, optionally with a speed cap: above `cap` km/h its throttle label is a brake."""

    def __init__(self, spec, device):
        path, _, cap = spec.partition("@cap")
        self.path = resolve(path)
        self.cap = float(cap) if cap else None
        self.model = PPO.load(self.path, device=device)

    def __str__(self):
        return f"{self.path}" + (f" (speed cap {self.cap:g} km/h)" if self.cap else "")

    def action(self, obs, speed_km_h):
        action = teacher_action(self.model, obs)
        if self.cap is not None and speed_km_h > self.cap:
            action = action.copy()
            action[1] = CAP_BRAKE
        return action


class IDMTeacher:
    """MetaDrive's rule-based IDMPolicy as a teacher (spec "idm"; "idm_look1" = LookaheadIDM, 1 m preview).

    It follows the route from the map itself (no images), so it changes lanes before an exit, which
    none of the RL teachers learned: on the block maps the spawn lane always matches the exit.
    Its action goes through the same action wrappers as the student's.
    """

    path = "idm"
    cap = None

    def __init__(self, look=None):
        self.policy = None
        self.look = look  # None: stock IDMPolicy; a number: LookaheadIDM (idm_lookahead.py) on every block

    def __str__(self):
        return "MetaDrive IDMPolicy" + (f" + lookahead {self.look:g} m (LookaheadIDM)" if self.look else "")

    def start_episode(self, agent):
        if self.look:
            from idm_lookahead import LookaheadIDM

            self.policy = LookaheadIDM(agent, 0, look=self.look)
            return
        from metadrive.policy.idm_policy import IDMPolicy

        self.policy = IDMPolicy(agent, 0)

    def action(self, obs, speed_km_h):
        return np.clip(np.array(self.policy.act(), dtype=np.float32), -1.0, 1.0)


def make_teacher(spec, device):
    s = spec.strip().lower()
    if s == "idm":
        return IDMTeacher()
    m = re.fullmatch(r"idm_look([0-9.]+)", s)  # e.g. idm_look1: LookaheadIDM with a 1 m route-following preview
    if m:
        return IDMTeacher(look=float(m.group(1)))
    return Teacher(spec, device)


NAVI_START = 9  # obs["state"][9:19] is MetaDrive's navigation info: next checkpoint (5) + the one after (5)


def _block_id(node):
    m = re.match(r"(\d+)", node)
    return int(m.group(1)) if m else 0


class BlockTeacher:
    """Picks the teacher by the map block the car is in (e.g. X, O, R, C on XSSORC).

    Blocks without their own teacher (straight 'S' roads, the start) use the teacher of the next
    block on the route, because each block teacher was trained on an "S + block" map.

    Each block teacher was trained on a map where its block is the end of the route, so on the
    block's last route segment it saw MetaDrive's "final segment" navigation: the second checkpoint
    is computed from the current lane. On a longer map the route goes on, which the teacher has
    never seen. With route_end_nav=True the teacher gets the navigation it would have seen there
    (only the teacher's input changes; the student keeps the real observation).
    """

    def __init__(self, by_letter, route_end_nav=True, lead=None):
        self.by_letter = by_letter
        self.route_end_nav = route_end_nav
        self.lead = lead or {}  # letter -> meters: that block's teacher also drives this far before it
        self.agent = None
        self.blocks = []

    def __str__(self):
        return ", ".join(f"{k}={t}" for k, t in self.by_letter.items()) + \
            ("; route-end navigation for teachers" if self.route_end_nav else "")

    def start_episode(self, agent):
        self.agent = agent
        for teacher in self.by_letter.values():
            if hasattr(teacher, "start_episode"):
                teacher.start_episode(agent)
        self.blocks = []
        for node in agent.navigation.checkpoints:
            m = re.match(r"(\d+)([A-Za-z])", node)
            if m and (not self.blocks or self.blocks[-1][0] != int(m.group(1))):
                self.blocks.append((int(m.group(1)), m.group(2)))

    def current_block(self):
        """(block id, letter) of the block whose teacher drives now."""
        # lane_index[1] is the node the lane leads to, which is named after the block the lane is in.
        block_id = _block_id(self.agent.lane_index[1])
        if self.lead:
            lead = self.lead_block()
            if lead is not None:
                return lead
        for b, letter in self.blocks:
            if b >= block_id and letter in self.by_letter:
                return b, letter
        b, letter = self.blocks[-1]
        if letter not in self.by_letter:
            letter = next(iter(self.by_letter))
        return b, letter

    def lead_block(self):
        """(block id, letter) if the car is within the lead distance before a --block-lead block."""
        nodes = self.agent.navigation.checkpoints
        end = self.agent.lane_index[1]
        if end not in nodes or nodes.index(end) + 1 >= len(nodes):
            return None
        nxt = nodes[nodes.index(end) + 1]
        m = re.match(r"(\d+)([A-Za-z])", nxt)
        if not m or m.group(2) not in self.lead or _block_id(end) == int(m.group(1)):
            return None
        lane = self.agent.lane
        remaining = lane.length - lane.local_coordinates(self.agent.position)[0]
        return (int(m.group(1)), m.group(2)) if remaining <= self.lead[m.group(2)] else None

    def current(self):
        return self.by_letter[self.current_block()[1]]

    def teacher_obs(self, obs, block_id):
        """obs with route-end navigation if the car is on the last route segment of `block_id`."""
        nav = self.agent.navigation
        i = nav._target_checkpoints_index[0]
        if i + 2 >= len(nav.checkpoints):
            return obs  # already the real end of the route
        if _block_id(nav.checkpoints[i + 1]) != block_id or _block_id(nav.checkpoints[i + 2]) == block_id:
            return obs  # not the block's last segment
        half = nav.CHECK_POINT_INFO_DIM
        second, _, _ = nav._get_info_for_checkpoint(
            lanes_id=1, ref_lane=nav.current_ref_lanes[0], ego_vehicle=self.agent)
        state = obs["state"].copy()
        state[NAVI_START + half:NAVI_START + 2 * half] = second
        return {**obs, "state": state}

    def action(self, obs, speed_km_h):
        block_id, letter = self.current_block()
        if self.route_end_nav:
            obs = self.teacher_obs(obs, block_id)
        return self.by_letter[letter].action(obs, speed_km_h)


def teacher_action(model, obs):
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        mean = model.policy.get_distribution(obs_tensor).distribution.mean
    return mean.cpu().numpy()[0]


def _student_env_worker(conn, config_override):
    """Runs the student's env in its own process (MetaDrive allows one engine per process)."""
    import torch  # noqa: F401  (must be imported before metadrive on Windows)
    from env_utils import make_metadrive_env as make_env

    env = make_env(config_override)
    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == "reset":
                obs, _ = env.reset(seed=arg)
                conn.send((obs, np.array(env.unwrapped.agent.position)))
            elif cmd == "step":
                obs, _, terminated, truncated, _ = env.step(arg)
                conn.send((obs, np.array(env.unwrapped.agent.position), terminated or truncated))
            else:
                break
    finally:
        env.close()
        conn.close()


class StudentEnv:
    """A second copy of the teacher's env with different visuals (e.g. flat terrain).

    Terrain is only visual (the collision ground is a plane), so driving both copies with the same
    actions gives the same trajectory: the teacher labels from its own images, while the student
    sees and learns from this env's images.
    """

    SYNC_TOLERANCE_M = 0.05

    def __init__(self, config_override):
        # MetaDrive's AssetLoader sets PYTHONUTF8="on", which a new Python 3.11 process rejects at startup.
        if os.environ.get("PYTHONUTF8") not in (None, "0", "1"):
            os.environ["PYTHONUTF8"] = "1"
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_student_env_worker, args=(child, config_override), daemon=True)
        self.proc.start()
        child.close()  # so recv() raises EOFError instead of hanging if the worker dies
        self.max_gap = 0.0
        self.position = None

    def reset(self, seed):
        self.conn.send(("reset", seed))
        obs, self.position = self.conn.recv()
        return obs

    def step(self, action):
        self.conn.send(("step", action))
        obs, self.position, done = self.conn.recv()
        return obs, done

    def check_sync(self, teacher_position):
        gap = float(np.linalg.norm(self.position - np.array(teacher_position)))
        self.max_gap = max(self.max_gap, gap)
        return gap <= self.SYNC_TOLERANCE_M

    def close(self):
        try:
            self.conn.send(("close", None))
        except (BrokenPipeError, EOFError, OSError):
            pass
        self.proc.join(timeout=30)


ENTRY_WEIGHT = {}  # letter -> (meters, factor): set by --entry-weight


def sample_weight(agent):
    """How many times a sample is repeated in training: FACTOR in the first METERS of a block."""
    if not ENTRY_WEIGHT:
        return 1
    start, end = agent.lane_index[0], agent.lane_index[1]
    m = re.match(r"(\d+)([A-Za-z])", end)
    if not m or m.group(2) not in ENTRY_WEIGHT or _block_id(start) == int(m.group(1)):
        return 1  # not the first lane of a weighted block
    meters, factor = ENTRY_WEIGHT[m.group(2)]
    lon = agent.lane.local_coordinates(agent.position)[0]
    return factor if lon <= meters else 1


PERTURB = {}  # set by --perturb: letters, prob, steps (lo, hi), mag (lo, hi)


def in_perturb_block(agent):
    """True on any lane that leads into (or is inside) a block listed in --perturb."""
    m = re.match(r"(\d+)([A-Za-z])", agent.lane_index[1])
    return bool(m) and m.group(2) in PERTURB["letters"]


class Perturber:
    """Recovery demonstrations: now and then push the steering one way for several steps, so the car
    really leaves the lane centre; the teacher's labels during and after it show how to come back.
    Only the executed action changes, never the recorded label."""

    def __init__(self):
        self.left = 0
        self.offset = 0.0
        self.events = 0
        self.steps = 0

    def apply(self, action, agent):
        if self.left == 0 and in_perturb_block(agent) and np.random.rand() < PERTURB["prob"]:
            lo, hi = PERTURB["steps"]
            self.left = np.random.randint(lo, hi + 1)
            self.offset = np.random.choice([-1.0, 1.0]) * np.random.uniform(*PERTURB["mag"])
            self.events += 1
        if self.left > 0:
            action = action.copy()
            action[0] += self.offset
            self.left -= 1
            self.steps += 1
        return action


def run_round(env, student, teachers, seeds, student_drives, noise, max_steps, buffers, whole_map=None,
              student_env=None, perturb=False):
    stats = {}  # label -> [arrived, episodes, summed route completion]
    desync = 0
    perturber = Perturber() if perturb and PERTURB else None
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        student_obs = student_env.reset(seed) if student_env else obs
        # whole_map: one teacher drives every route on this map (no direction split).
        direction = whole_map or route_direction(env)
        stats.setdefault(direction, [0, 0, 0.0])
        teacher = teachers.get(direction, teachers["default"])
        agent = env.unwrapped.agent
        if hasattr(teacher, "start_episode"):
            teacher.start_episode(agent)
        for _ in range(max_steps):
            label = np.clip(teacher.action(obs, agent.speed_km_h), -1.0, 1.0)
            buffers["image"].append(np.round(student_obs["image"] * 255).astype(np.uint8))
            buffers["state"].append(student_obs["state"].astype(np.float32))
            buffers["action"].append(label.astype(np.float32))
            buffers["weight"].append(sample_weight(agent))

            if student_drives:
                action, _ = student.predict(student_obs, deterministic=True)
            else:
                action = label
            if noise > 0:
                action = action + np.random.normal(0.0, noise, size=action.shape)
            if perturber:
                action = perturber.apply(action, agent)
            action = np.clip(action, -1.0, 1.0)
            obs, _, terminated, truncated, info = env.step(action)
            if student_env:
                student_obs, student_done = student_env.step(action)
                if not student_env.check_sync(agent.position) or student_done != (terminated or truncated):
                    desync += 1
                    break  # the two copies drifted apart: drop the rest of this episode
            else:
                student_obs = obs
            if terminated or truncated:
                break
        stats[direction][0] += int(bool(info.get("arrive_dest")))
        stats[direction][1] += 1
        stats[direction][2] += float(info.get("route_completion", 0.0))
    if desync:
        print(f"  WARNING: {desync} episode(s) stopped early because the student env drifted "
              f"(max gap {student_env.max_gap:.3f} m)", flush=True)
    if perturber:
        print(f"  perturbations: {perturber.events} events, {perturber.steps} steps", flush=True)
    return stats


def train_student(student, buffers, epochs, batch_size, lr, device):
    # Batches are stacked one at a time: stacking the whole buffer would need a second full copy.
    images = buffers["image"]
    states = buffers["state"]
    actions = buffers["action"]
    optimizer = torch.optim.Adam(student.policy.parameters(), lr=lr)
    student.policy.set_training_mode(True)
    weights = np.asarray(buffers["weight"], dtype=np.int64)
    pool = np.repeat(np.arange(len(actions)), weights)  # weighted samples appear several times
    if len(pool) > len(actions):
        print(f"  weighted samples: {(weights > 1).sum()} x{weights.max()} -> {len(pool)} per epoch", flush=True)
    n = len(pool)
    for epoch in range(epochs):
        order = pool[np.random.permutation(n)]
        total = 0.0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            obs = {
                "image": torch.as_tensor(np.stack([images[i] for i in idx]), device=device).float() / 255.0,
                "state": torch.as_tensor(np.stack([states[i] for i in idx]), device=device),
            }
            target = torch.as_tensor(np.stack([actions[i] for i in idx]), device=device)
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
    return " | ".join(f"{d} {a}/{n} (completion {100 * c / n:.0f}%)" for d, (a, n, c) in stats.items() if n)


def run_tasks(tasks, student, student_drives, noise, max_steps, buffers, env_extra=None, student_extra=None,
              perturb=False):
    """Run every (map, seeds, teachers, whole_map) task; one env at a time (one engine per process).

    env_extra: config for the teachers' env (e.g. {"height_scale": 1}).
    student_extra: if set, the student sees a synced copy of the env with this config on top.
    """
    all_stats = {}
    for map_name, seeds, teachers, whole_map in tasks:
        config = {"map": map_name, "start_seed": min(seeds), "num_scenarios": max(seeds) - min(seeds) + 1,
                  **(env_extra or {})}
        student_env = StudentEnv({**config, **student_extra}) if student_extra else None
        env = make_metadrive_env(config)
        try:
            stats = run_round(env, student, teachers, seeds, student_drives, noise, max_steps, buffers, whole_map,
                              student_env, perturb)
        finally:
            env.close()
            if student_env:
                student_env.close()
        for k, values in stats.items():
            all_stats[k] = [x + y for x, y in zip(all_stats.get(k, [0, 0, 0.0]), values)]
    return all_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", action="append", default=[],
                        help="DIRECTION=PATH[@capN], where DIRECTION is left, straight, right or default. "
                             "@cap40 makes the teacher's label brake whenever the car is above 40 km/h. "
                             "'default' is required and covers directions without their own teacher.")
    parser.add_argument("--block-teacher", action="append", default=[],
                        help="LETTER=PATH[@capN]: teacher for one block type of --map (e.g. X, O, R, C on "
                             "XSSORC), picked by the block the car is in. Replaces --teacher.")
    parser.add_argument("--no-route-end-nav", action="store_true",
                        help="With --block-teacher: give teachers the real navigation instead of the "
                             "route-end navigation they saw on their own block maps.")
    parser.add_argument("--block-lead", action="append", default=[],
                        help="LETTER=METERS: with --block-teacher, that block's teacher also labels the last "
                             "METERS of the road before the block (e.g. C=20).")
    parser.add_argument("--entry-weight", action="append", default=[],
                        help="LETTER=METERS:FACTOR: repeat the samples from the first METERS of a block "
                             "(its first lane) FACTOR times in training, e.g. C=20:5.")
    parser.add_argument("--perturb", default=None,
                        help="LETTERS:PROB:STEPS_LO-STEPS_HI:MAG_LO-MAG_HI, e.g. C:0.02:5-10:0.15-0.4. In those "
                             "blocks, with probability PROB per step, add a steering offset of MAG (random sign) "
                             "for STEPS steps, in the noisy teacher round and every student round. The labels "
                             "are not changed, so they show how to recover. Use only where the teacher can "
                             "recover (e.g. IDM).")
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
    parser.add_argument("--extra-map-seeds", action="append", default=[],
                        help="MAP=A-B: seeds for one --extra-map (default: --extra-seeds), e.g. SC=201-280.")
    parser.add_argument("--extra-seeds", type=int, nargs="+", default=list(range(1, 21)))
    parser.add_argument("--height-scale", type=float, default=None,
                        help="Terrain height of the teachers' env (MetaDrive default 50; 1 = flat).")
    parser.add_argument("--student-height-scale", type=float, default=None,
                        help="Let the student see a synced copy of the env with this terrain height "
                             "(e.g. 1 = flat) while the teachers keep their own view.")
    args = parser.parse_args()
    env_extra = {"height_scale": args.height_scale} if args.height_scale is not None else {}
    student_extra = ({"height_scale": args.student_height_scale}
                     if args.student_height_scale is not None else None)
    if student_extra:
        print(f"Student sees terrain height {args.student_height_scale:g}; teachers see "
              f"{args.height_scale if args.height_scale is not None else 'the default'}")

    teacher_paths = {}
    for item in args.teacher:
        direction, _, path = item.partition("=")
        if direction not in (*DIRECTIONS, "default") or not path:
            parser.error(f"Bad --teacher value: {item}")
        teacher_paths[direction] = path
    block_paths = {}
    for item in args.block_teacher:
        letter, _, path = item.partition("=")
        if len(letter) != 1 or not path:
            parser.error(f"Bad --block-teacher value: {item}")
        block_paths[letter] = path
    if block_paths and teacher_paths:
        parser.error("Use either --teacher or --block-teacher, not both.")
    if not block_paths and "default" not in teacher_paths:
        parser.error("A 'default' teacher is required.")

    for item in args.entry_weight:
        letter, _, rest = item.partition("=")
        meters, _, factor = rest.partition(":")
        if len(letter) != 1 or not meters or not factor:
            parser.error(f"Bad --entry-weight value: {item}")
        ENTRY_WEIGHT[letter] = (float(meters), int(factor))
    if ENTRY_WEIGHT:
        print(f"Entry sample weights: {ENTRY_WEIGHT}")
    if args.perturb:
        try:
            letters, prob, steps, mag = args.perturb.split(":")
            PERTURB.update(letters=set(letters), prob=float(prob),
                           steps=tuple(int(x) for x in steps.split("-")),
                           mag=tuple(float(x) for x in mag.split("-")))
        except ValueError:
            parser.error(f"Bad --perturb value: {args.perturb}")
        print(f"Recovery perturbations: {PERTURB}")

    device = select_training_device()
    print(f"Using device: {device}")
    if block_paths:
        by_letter = {k: make_teacher(spec, device) for k, spec in block_paths.items()}
        for k, t in by_letter.items():
            print(f"Block teacher {k}: {t}")
        lead = {}
        for item in args.block_lead:
            letter, _, meters = item.partition("=")
            if letter not in by_letter or not meters:
                parser.error(f"Bad --block-lead value: {item}")
            lead[letter] = float(meters)
        if lead:
            print(f"Block teachers also drive before their block: {lead}")
        teachers = {"default": BlockTeacher(by_letter, route_end_nav=not args.no_route_end_nav, lead=lead)}
        print(f"Teachers get route-end navigation on their block's last segment: {not args.no_route_end_nav}")
        if not args.init:
            parser.error("--init is required with --block-teacher.")
    else:
        teachers = {d: make_teacher(spec, device) for d, spec in teacher_paths.items()}
        for d, t in teachers.items():
            print(f"Teacher {d:8s}: {t}")

    if not args.init and isinstance(teachers["default"], IDMTeacher):
        parser.error("--init is required when the default teacher is idm.")
    init_path = resolve(args.init) if args.init else teachers["default"].path
    student = PPO.load(init_path, device=device)
    print(f"Student starts from: {init_path}")

    output = saved_model_path(resolve(args.output))
    output.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(exist_ok=True)

    tasks = [(args.map, args.seeds, teachers, args.map if block_paths else None)]
    for item in args.extra_map:
        map_name, _, path = item.partition("=")
        if not path:
            parser.error(f"Bad --extra-map value: {item}")
        teacher = make_teacher(path, device)
        print(f"Extra map {map_name}: teacher {teacher}")
        map_seeds = args.extra_seeds
        for spec in args.extra_map_seeds:
            name, _, rng = spec.partition("=")
            if name == map_name:
                a, _, b = rng.partition("-")
                map_seeds = list(range(int(a), int(b) + 1))
        print(f"Extra map {map_name}: {len(map_seeds)} seeds ({map_seeds[0]}-{map_seeds[-1]})")
        tasks.append((map_name, map_seeds, {"default": teacher, map_name: teacher}, map_name))
    buffers = {"image": [], "state": [], "action": [], "weight": []}
    try:
        print("\n== Round 0: teachers drive (clean + noisy)", flush=True)
        stats = run_tasks(tasks, student, False, 0.0, args.max_steps, buffers, env_extra, student_extra)
        print(f"  teachers: {format_stats(stats)}")
        run_tasks(tasks, student, False, args.noise, args.max_steps, buffers, env_extra, student_extra,
                  perturb=True)
        print(f"  samples: {len(buffers['action'])}", flush=True)
        train_student(student, buffers, args.epochs, args.batch_size, args.learning_rate, device)

        for rnd in range(1, args.rounds + 1):
            print(f"\n== Round {rnd}: student drives, teachers label", flush=True)
            stats = run_tasks(tasks, student, True, 0.0, args.max_steps, buffers, env_extra, student_extra,
                              perturb=True)
            print(f"  student (before this round's training): {format_stats(stats)}")
            print(f"  samples: {len(buffers['action'])}", flush=True)
            train_student(student, buffers, args.epochs, args.batch_size, args.learning_rate, device)
            checkpoint = CHECKPOINT_DIR / f"{output.stem}_round{rnd}.zip"
            student.save(checkpoint)
            print(f"  saved {checkpoint}", flush=True)

        print("\n== Final check: student drives", flush=True)
        stats = run_tasks(tasks, student, True, 0.0, args.max_steps, {"image": [], "state": [], "action": [], "weight": []},
                          env_extra, student_extra)
        print(f"  student: {format_stats(stats)}")
    finally:
        pass

    student.metadrive_map = args.map
    student.save(output)
    save_model_metadata(output, map=args.map)
    if student_extra:
        print(f"NOTE: evaluate this student with height_scale={args.student_height_scale:g}")
    print(f"\nSaved student model to {output}")


if __name__ == "__main__":
    main()
