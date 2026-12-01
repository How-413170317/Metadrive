# python continue_train.py --timesteps 50000 --learning-rate 1e-4

import argparse
import math
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from config import MODEL_DIR, CHECKPOINT_DIR, LOG_DIR, MODEL_PATH, METADRIVE_CONFIG
from env_utils import build_vec_env
from model_metadata import resolve_model_map, save_model_metadata, saved_model_path
from training_device import select_training_device
from training_progress import training_callbacks


PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_model_path(path_value):
    model_path = Path(path_value)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    return model_path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=25_000)
    parser.add_argument("--model-path", type=str, default=str(MODEL_PATH))
    parser.add_argument("--checkpoint-freq", type=int, default=5_000)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument(
        "--map",
        dest="map_name",
        help="Override the stored MetaDrive map; omit to reuse the previous map.",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=None,
        help="Entropy bonus that encourages exploration (e.g. 0.01); omit to keep the model's value.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Train only on these scenario seeds (e.g. routes that require a turn).",
    )
    parser.add_argument(
        "--reset-std",
        type=float,
        default=None,
        help="Reset the policy's action std to this value (e.g. 0.6) to restore exploration.",
    )
    parser.add_argument(
        "--reset-steer-std",
        type=float,
        default=None,
        help="Reset only the steering std (action dim 0, e.g. 0.3); throttle std is kept.",
    )
    parser.add_argument(
        "--out-of-route-done",
        action="store_true",
        help="Training only: end the episode (out_of_road penalty) as soon as the car leaves "
        "the route's road, e.g. drifting into oncoming lanes.",
    )
    parser.add_argument(
        "--speed-penalty",
        type=str,
        default=None,
        help="Training only: reward penalty for speeding, per block letter in km/h, e.g. "
        "'O=31,S=31,C=31,R=36,X=36'. Each step loses --speed-penalty-coef per km/h above the limit.",
    )
    parser.add_argument("--speed-penalty-coef", type=float, default=0.02)
    parser.add_argument(
        "--speed-cap",
        type=float,
        default=None,
        help="Training only: brake (throttle -0.5) whenever the car is above this speed in km/h, "
        "so RL only has to learn steering. Distil the result with distill.py PATH@capN.",
    )
    parser.add_argument(
        "--mix-maps",
        nargs="+",
        default=None,
        help="Train on several maps at once, one subprocess per map (e.g. X XSSORC). "
        "Overrides --map; the last map is stored as the model's map.",
    )
    parser.add_argument(
        "--height-scale",
        type=float,
        default=None,
        help="Terrain height (MetaDrive default 50; 1 = flat, as used by models from "
        "distill.py --height-scale 1 / --student-height-scale 1).",
    )
    parser.add_argument(
        "--critic-warmup",
        type=int,
        default=0,
        help="First train only the value head for this many steps (policy and image features frozen). "
        "Use after distill.py, which trains the actions but not the value network.",
    )
    parser.add_argument(
        "--target-kl",
        type=float,
        default=None,
        help="Stop a PPO update early once the policy moved this far (approx KL, e.g. 0.02).",
    )
    parser.add_argument(
        "--freeze-features",
        action="store_true",
        help="Keep the shared image/state feature extractor frozen during RL, so value-loss gradients "
        "cannot change the features the policy uses.",
    )
    args = parser.parse_args()

    MODEL_DIR.mkdir(exist_ok=True)
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)

    device = select_training_device()
    print(f"Using device: {device}")

    model_path = resolve_model_path(args.model_path)
    env_config = {}
    if args.out_of_route_done:
        env_config["out_of_route_done"] = True
        print("Training with out_of_route_done=True")
    if args.speed_cap is not None:
        if args.speed_cap <= 0:
            raise ValueError("--speed-cap must be positive")
        env_config["speed_cap"] = args.speed_cap
    if args.speed_penalty:
        limits = {}
        for item in args.speed_penalty.split(","):
            letter, _, kmh = item.partition("=")
            limits[letter.strip()] = float(kmh)
        env_config["speed_penalty"] = limits
        env_config["speed_penalty_coef"] = args.speed_penalty_coef
    if args.height_scale is not None:
        env_config["height_scale"] = args.height_scale
        print(f"Terrain height scale: {args.height_scale:g}")

    if args.mix_maps:
        map_name = args.mix_maps[-1]
        print(f"Using mixed maps: {args.mix_maps}")
        env = build_vec_env(env_config, seeds=args.seeds, maps=args.mix_maps)
        # Loading with the env rebuilds the rollout buffer for the new number of envs.
        model = PPO.load(model_path, env=env, device=device)
    else:
        model = PPO.load(model_path, device=device)
        map_name = resolve_model_map(
            model_path,
            args.map_name,
            model=model,
            default_map=METADRIVE_CONFIG["map"],
        )
        print(f"Using map: {map_name}")
        env_config["map"] = map_name
        env = build_vec_env(env_config, seeds=args.seeds)
        model.set_env(env)
    model.metadrive_map = map_name

    model.learning_rate = 1e-4
    model.lr_schedule = lambda _: 1e-4

    if args.learning_rate is not None:
        lr = args.learning_rate

        model.learning_rate = lr
        model.lr_schedule = lambda _: lr

        print(f"Override learning rate: {lr}")

    if args.ent_coef is not None:
        model.ent_coef = args.ent_coef
        print(f"Override entropy coefficient: {args.ent_coef}")

    if args.reset_std is not None:
        if args.reset_std <= 0:
            raise ValueError("--reset-std must be positive")
        old_std = model.policy.log_std.exp().detach().cpu().numpy()
        with torch.no_grad():
            model.policy.log_std.fill_(math.log(args.reset_std))
        print(f"Reset action std: {old_std.round(3).tolist()} -> {args.reset_std}")

    if args.reset_steer_std is not None:
        if args.reset_steer_std <= 0:
            raise ValueError("--reset-steer-std must be positive")
        old_std = model.policy.log_std.exp().detach().cpu().numpy()
        with torch.no_grad():
            model.policy.log_std[0] = math.log(args.reset_steer_std)
        new_std = model.policy.log_std.exp().detach().cpu().numpy()
        print(f"Reset steering std: {old_std.round(3).tolist()} -> {new_std.round(3).tolist()}")

    checkpoint_callback = CheckpointCallback(
        save_freq=args.checkpoint_freq,
        save_path=str(CHECKPOINT_DIR),
        # Name checkpoints after the model so separate runs never overwrite each other.
        name_prefix=f"{saved_model_path(model_path).stem}_continue",
    )
    callbacks = training_callbacks(checkpoint_callback, args.timesteps)

    if args.target_kl is not None:
        model.target_kl = args.target_kl
        print(f"Target KL: {args.target_kl}")

    policy = model.policy
    actor_params = (list(policy.mlp_extractor.policy_net.parameters())
                    + list(policy.action_net.parameters()) + [policy.log_std])
    feature_params = list(policy.features_extractor.parameters())
    if not policy.share_features_extractor:
        feature_params += list(policy.pi_features_extractor.parameters())

    def set_trainable(params, flag):
        for p in params:
            p.requires_grad_(flag)

    try:
        if args.critic_warmup > 0:
            print(f"Critic warm-up: training only the value head for {args.critic_warmup} steps", flush=True)
            set_trainable(actor_params + feature_params, False)
            model.learn(
                total_timesteps=args.critic_warmup,
                reset_num_timesteps=False,
                callback=training_callbacks(CheckpointCallback(
                    save_freq=10**9, save_path=str(CHECKPOINT_DIR), name_prefix="unused"), args.critic_warmup),
                progress_bar=True,
            )
            set_trainable(actor_params, True)
            set_trainable(feature_params, not args.freeze_features)
            # Adam's running moments for the frozen params are still empty, so unfreezing is clean.
            print("Critic warm-up done; training the policy", flush=True)
        elif args.freeze_features:
            set_trainable(feature_params, False)
        if args.freeze_features:
            print("Feature extractor frozen", flush=True)

        print("Starting PPO training and collecting environment steps...", flush=True)
        model.learn(
            total_timesteps=args.timesteps,
            reset_num_timesteps=False,
            callback=callbacks,
            progress_bar=True,
        )
        model.save(model_path)
    finally:
        env.close()

    model_path = saved_model_path(model_path)
    metadata_path = save_model_metadata(model_path, map=map_name, mix_maps=args.mix_maps)
    print(f"Updated model saved to {model_path}")
    print(f"Saved model metadata to {metadata_path}")

if __name__ == "__main__":
    main()
