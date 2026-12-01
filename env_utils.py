from metadrive import MetaDriveEnv
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from config import METADRIVE_CONFIG

from wrappers.turn_slowdown import TurnSlowDownWrapper
from wrappers.squeeze_image_stack import ImagePreprocessWrapper
from wrappers.seed_list import SeedListWrapper
from wrappers.speed_cap import SpeedCapWrapper
from wrappers.speed_penalty import SpeedPenaltyWrapper

def make_metadrive_env(config_override=None, seeds=None):
    config = dict(METADRIVE_CONFIG)

    if config_override:
        config.update(config_override)
    # Not a MetaDrive option: handled by SpeedCapWrapper below.
    speed_cap = config.pop("speed_cap", None)
    # Not MetaDrive options either: handled by SpeedPenaltyWrapper below.
    speed_penalty = config.pop("speed_penalty", None)
    speed_penalty_coef = config.pop("speed_penalty_coef", 0.02)

    if seeds:
        # MetaDrive only accepts seeds inside one contiguous range.
        config["start_seed"] = min(seeds)
        config["num_scenarios"] = max(seeds) - min(seeds) + 1

    print("num_scenarios =", config.get("num_scenarios"))
    print("start_seed =", config.get("start_seed"))
    print("map =", config.get("map"))

    env = MetaDriveEnv(config)

    env = TurnSlowDownWrapper(
        env,
        max_throttle = 0.6,
        turn_slow_factor = 0.8,
    )

    if speed_cap:
        print(f"Speed cap: brake above {speed_cap} km/h")
        env = SpeedCapWrapper(env, speed_cap)

    if speed_penalty:
        print(f"Speed penalty: {speed_penalty_coef} per km/h above {speed_penalty}")
        env = SpeedPenaltyWrapper(env, speed_penalty, speed_penalty_coef)

    env = ImagePreprocessWrapper(env)

    if seeds:
        print(f"Training seeds ({len(seeds)}): {sorted(seeds)}")
        env = SeedListWrapper(env, seeds)

    return env

def build_vec_env(config_override=None, seeds=None, maps=None):
    if maps:
        # MetaDrive allows one engine per process, so each map runs in its own subprocess.
        def _make_map_env(map_name):
            override = dict(config_override or {})
            override["map"] = map_name
            return lambda: make_metadrive_env(override, seeds=seeds)

        env = SubprocVecEnv([_make_map_env(m) for m in maps], start_method="spawn")
        return VecMonitor(env)

    def _make_env():
        return make_metadrive_env(config_override, seeds=seeds)

    env = DummyVecEnv([_make_env])
    env = VecMonitor(env)
    return env

def get_final_status(info):
    if info.get("arrive_dest"):
        return "arrive_dest"
    if info.get("crash"):
        return "crash"
    if info.get("out_of_road"):
        return "out_of_road"
    if info.get("max_step"):
        return "max_step"
    return "unknown"

def print_scoreboard(total_reward, steps, info):
    route_completion = info.get("route_completion", 0.0) * 100
    final_status = get_final_status(info)

    print()
    print("=" * 48)
    print("MetaDrive Evaluation Scoreboard")
    print("=" * 48)
    print(f"Final status     : {final_status}")
    print(f"Route completion : {route_completion:.1f}%")
    print(f"Total steps      : {steps}")
    print(f"Total reward     : {total_reward:.2f}")
    print("=" * 48)