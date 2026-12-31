"""Isaac Lab 2.1 + RSL-RL 2.3 entry point for the v5 env (forward-only walking task on a rigid ball).

Interface is unchanged from v2/v3 (contract go2-ball-57-v2, 57-dim observation, 12-dim action).
Warm start: pass --resume <model_2249.pt> (P4/2250). The loaded checkpoint's iteration index is
recorded in the logs/summary, the run's own iteration counter restarts at 0, and the action noise
std is optionally reset with --reset_noise_std (0 keeps the loaded value)."""
import argparse
import copy
import datetime
import json
import os
import time
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


def parse_milestones(text, total):
    """Turn "100,250,500" into sorted unique milestone iterations within 1..total."""
    items = [item.strip() for item in str(text).split(",") if item.strip()]
    if not items:
        return []
    try:
        values = sorted({int(item) for item in items})
    except ValueError:
        raise ValueError("--milestones must be comma-separated positive integers")
    if values[0] < 1 or values[-1] > total:
        raise ValueError(f"Each milestone must be between 1 and --iterations ({total})")
    return values


def read_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="warm-start checkpoint, e.g. P4/2250 model_2249.pt")
    parser.add_argument("--reset_noise_std", type=float, default=0.25,
                        help="action noise std after warm start (0 keeps the checkpoint value)")
    parser.add_argument("--warm_load_optimizer", type=int, default=0,
                        help="1 = also load the checkpoint optimizer state; 0 = fresh optimizer")
    parser.add_argument("--run_iteration_offset", type=int, default=0,
                        help="start this run's own iteration numbering at this value (use the previous run's "
                             "completed count when continuing so milestones keep global numbers)")
    parser.add_argument("--initial_speed", type=float, default=.025)
    parser.add_argument("--height_offset", type=float, default=0.)
    parser.add_argument("--enable_dr", type=int, default=1, help="1 = DrEureka-style domain randomization on")
    parser.add_argument("--command_forward_min", type=float, default=0.06, help="min +X ball velocity command, m/s")
    parser.add_argument("--command_forward_max", type=float, default=0.12, help="max +X ball velocity command, m/s")
    parser.add_argument("--resample_s", type=float, default=5.0, help="command resample interval in seconds")
    parser.add_argument("--zero_cmd_prob", type=float, default=0.20, help="probability of a zero command")
    parser.add_argument("--w_action_abs", type=float, default=0.15, help="penalty weight on mean |action|")
    parser.add_argument("--w_sat", type=float, default=0.2, help="penalty weight on action saturation above sat_threshold")
    parser.add_argument("--entropy_coef", type=float, default=0.003, help="PPO entropy coefficient")
    parser.add_argument("--milestones", default="",
                        help="Comma-separated cumulative PPO iteration targets of THIS run. Each target exports its own "
                             "policy package directory (iter-XXXX) without touching the environment. "
                             "Leave empty for the original single-shot behaviour.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 4 or args.iterations < 1 or args.initial_speed < 0:
        parser.error("Use >= 4 environments, >= 1 iteration and a nonnegative speed range")
    if args.command_forward_min < 0 or args.command_forward_max < args.command_forward_min or args.resample_s <= 0:
        parser.error("Forward command range must satisfy 0 <= min <= max; resample interval must be positive")
    if not (0.0 <= args.zero_cmd_prob <= 1.0):
        parser.error("--zero_cmd_prob must be within [0, 1]")
    try:
        args.milestone_list = parse_milestones(args.milestones, args.iterations)
    except ValueError as error:
        parser.error(str(error))
    return args


def runner_config(entropy_coef=0.003):
    return {
        "num_steps_per_env": 24, "save_interval": 50, "empirical_normalization": False,
        "logger": "tensorboard",
        "policy": {
            "class_name": "ActorCritic", "init_noise_std": .35,
            "actor_hidden_dims": [128, 128, 64], "critic_hidden_dims": [128, 128, 64],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO", "num_learning_epochs": 5, "num_mini_batches": 4,
            "learning_rate": .001, "schedule": "adaptive", "gamma": .99, "lam": .95,
            "entropy_coef": entropy_coef, "desired_kl": .01, "max_grad_norm": 1.,
            "value_loss_coef": 1., "use_clipped_value_loss": True, "clip_param": .2,
        },
    }


def save_json(out, data):
    out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def env_config(cfg):
    keys = (
        "command_forward_min", "command_forward_max", "command_resample_s", "zero_command_prob",
        "enable_dr", "dr_ball_mass_range", "dr_ball_friction_range", "dr_ball_restitution_range",
        "dr_ball_drag_range", "dr_robot_friction_range", "dr_robot_restitution_range",
        "dr_robot_payload_mass_range", "dr_motor_strength_range", "dr_latency_steps_range",
        "dr_push_robot_interval_s", "dr_robot_push_vel_range", "dr_push_ball_interval_s",
        "dr_ball_push_vel_range", "w_upright", "w_centered", "w_height", "w_quiet_ball", "w_quiet_body",
        "w_smooth", "w_action", "w_vel_track_x", "w_vel_track_y", "w_base_track_x", "w_base_track_y",
        "w_yaw_track", "w_progress", "w_gait", "w_clearance", "w_alternation", "w_alt_landing", "w_slip",
        "vel_track_sigma_x", "vel_track_sigma_y", "yaw_track_sigma", "slip_sigma", "clearance_ref",
        "alternation_window_s", "min_landing_air_time", "contact_threshold_n",
        "initial_speed_bound", "initial_height_offset", "episode_length_s",
        "w_action_abs", "w_sat", "sat_threshold",
    )
    out = {}
    for key in keys:
        value = getattr(cfg, key)
        out[key] = list(value) if isinstance(value, tuple) else value
    return out


def export_package(pkg_dir, runner, args, config, reference_obs, done, start_done, elapsed):
    """Write a self-contained candidate package: pt, onnx, contract, config, samples, summary.

    The reference observations are the ones cached at startup from the training environment,
    taken from an environment with a positive forward command when possible.
    They are only fed through the current actor weights, so no env reset/step happens here.
    """
    import torch
    import onnx
    from isaac.ball_contract_v2 import CONTRACT, OBS_DIM, HOME, ACTION_SCALE

    pkg_dir.mkdir(parents=True, exist_ok=False)
    actor = copy.deepcopy(runner.alg.policy.actor).cpu().eval()
    if not all(torch.isfinite(t).all().item() for t in actor.parameters()):
        raise RuntimeError("Training produced non-finite weights.")
    runner.save(str(pkg_dir / "policy.pt"))
    run_ckpt = pkg_dir.parent / "run" / f"model_{done - 1}.pt"
    save_json(pkg_dir / "contract.json", CONTRACT)
    save_json(pkg_dir / "config.json", config)
    home = torch.tensor(HOME, dtype=torch.float32)
    samples = []
    with torch.inference_mode():
        x = reference_obs.detach().to("cpu", torch.float32)
        actions = actor(x)
        if not torch.isfinite(actions).all():
            raise RuntimeError("Non-finite diagnostic action.")
        commands = home + ACTION_SCALE * actions.clamp(-1, 1)
        for i in range(x.shape[0]):
            samples.append({"obs": x[i].tolist(), "action": actions[i].tolist(),
                            "command_rad": commands[i].tolist()})
    save_json(pkg_dir / "samples.json", samples)
    dummy = torch.zeros((1, OBS_DIM))
    torch.onnx.export(actor, dummy, str(pkg_dir / "policy.onnx"), opset_version=17,
                      input_names=["obs"], output_names=["actions"])
    onnx.checker.check_model(str(pkg_dir / "policy.onnx"))
    summary = {
        "contract_version": CONTRACT["version"],
        "iterations_in_this_run": done - start_done,
        "completed_iterations": done,
        "native_checkpoint_index": done - 1,
        "start_iteration": start_done,
        "samples_in_this_run": (done - start_done) * args.num_envs * runner_config(args.entropy_coef)["num_steps_per_env"],
        "seconds_training": round(elapsed, 2),
        "num_envs": args.num_envs, "seed": args.seed,
        "simulation": "Isaac Lab / PhysX", "deployment": "not evaluated",
        "mujoco_adapter": CONTRACT["mujoco_adapter"],
        "ball_model": "free rigid sphere (radius %.2f m, nominal mass %.2f kg, shell inertia); radius not randomized" % (
            CONTRACT["ball_radius_m"], CONTRACT["ball_mass_kg"]),
        "episode_length_s": float(config.get("env", {}).get("episode_length_s", 0.0)),
        "checkpoint": ("policy.pt in this directory (rsl_rl save; its 'iter' field is the last completed "
                       "0-based update index of THIS run = native_checkpoint_index)"),
        "checkpoint_in_run_dir": f"run/model_{done - 1}.pt",
        "checkpoint_in_run_dir_present": run_ckpt.is_file(),
        "warm_start": config.get("warm_start"),
        "reference_samples": len(samples),
        "reference_observation_source": ("10 observations (57-dim, including the sampled command) cached from the "
                                         "startup zero-action check of one environment with a positive forward "
                                         "command when available; current actor weights re-evaluated without "
                                         "env reset/step"),
        "reference_command_body": config.get("reference_command_body"),
        "reference_has_positive_command": config.get("reference_has_positive_command"),
        "reward_version": ("v5: forward-only +X ball velocity command (%.2f-%.2f m/s, zero prob %.2f, vy=yaw=0), "
                           "60 s episodes, command-normalised x/y tracking, dense forward progress, fixed "
                           "ball-surface slip penalty, foot clearance, alternating footfalls; interface identical "
                           "to go2-ball-57-v2") % (
            float(config.get("env", {}).get("command_forward_min", 0.0)),
            float(config.get("env", {}).get("command_forward_max", 0.0)),
            float(config.get("env", {}).get("zero_command_prob", 0.0))),
        "action_stats_from_reference_obs": {
            "abs_mean": float(actions.abs().mean()),
            "abs_max": float(actions.abs().max()),
            "saturation_fraction_gt_0.9": float((actions.abs() > 0.9).float().mean()),
        },
        "curriculum_at_export": config.get("curriculum_at_export", {}).get(str(done), {}),
        "environment_state_at_export": config.get("curriculum_at_export", {}).get(str(done), {}),
        "exported_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    save_json(pkg_dir / "summary.json", summary)
    return summary


def train(args):
    import torch
    import onnx
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from isaac.ball_contract_v2 import CONTRACT, OBS_DIM, ACT_DIM, HOME, ACTION_SCALE
    from isaac.ball_env_v5 import BallEnvV5Cfg, BallEnvV5

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = BallEnvV5Cfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device or "cuda:0"
    cfg.seed = args.seed
    cfg.initial_speed_bound = args.initial_speed
    cfg.initial_height_offset = args.height_offset
    cfg.enable_dr = bool(args.enable_dr)
    cfg.command_forward_min = args.command_forward_min
    cfg.command_forward_max = args.command_forward_max
    cfg.command_resample_s = args.resample_s
    cfg.zero_command_prob = args.zero_cmd_prob
    cfg.w_action_abs = args.w_action_abs
    cfg.w_sat = args.w_sat
    if os.environ.get("GO2_USD_PATH"):
        cfg.robot.spawn.usd_path = os.environ["GO2_USD_PATH"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable, refusing to start the GPU training run.")
    save_json(out / "contract.json", CONTRACT)
    config = {
        "args": {k: v if isinstance(v, (bool, float, int, str, type(None))) else str(v)
                 for k, v in vars(args).items()},
        "milestone_list": args.milestone_list,
        "env": env_config(cfg),
        "robot_asset": str(cfg.robot.spawn.usd_path),
        "runner": runner_config(args.entropy_coef), "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
    }
    save_json(out / "config.json", config)
    print(f"GO2_ASSET {cfg.robot.spawn.usd_path}", flush=True)
    raw = BallEnvV5(cfg=cfg)
    config["domain_randomization_samples"] = raw.dr_summary()
    save_json(out / "config.json", config)
    if raw.dr:
        print("GO2_DR_APPLIED " + json.dumps(raw.dr_summary()), flush=True)
    env = RslRlVecEnvWrapper(raw)
    try:
        obs, _ = env.reset()
        assert tuple(obs.shape) == (args.num_envs, OBS_DIM), tuple(obs.shape)
        if not torch.isfinite(obs).all():
            raise RuntimeError("Non-finite initial observation.")
        # make sure the reference sample set contains at least one positive (non-zero) forward command
        tries = 0
        while not bool((raw.commands[:, 0] > 0.0).any()) and tries < 5:
            obs, _ = env.reset()
            tries += 1
        pos = torch.nonzero(raw.commands[:, 0] > 0.0, as_tuple=False).flatten()
        ref_idx = int(pos[0].item()) if pos.numel() else 0
        config["reference_command_body"] = [float(v) for v in raw.commands[ref_idx].tolist()]
        config["reference_has_positive_command"] = bool(raw.commands[ref_idx, 0] > 0.0)
        config["reference_env_index"] = ref_idx
        save_json(out / "config.json", config)
        print("GO2_REF_SAMPLE env=%d command=%s positive=%s" % (
            ref_idx, json.dumps(config["reference_command_body"]), config["reference_has_positive_command"]), flush=True)
        print(f"GO2_ENV_READY obs={tuple(obs.shape)} actuators={env.num_actions} feet={raw.foot_names} state={json.dumps(raw.curriculum_state())}", flush=True)
        if env.num_actions != ACT_DIM:
            raise RuntimeError("Action dimension disagrees with deployment contract.")
        reference_obs = []
        with torch.no_grad():
            zero = torch.zeros((args.num_envs, ACT_DIM), device=raw.device)
            for step in range(10):
                reference_obs.append(obs[ref_idx].detach().to("cpu", torch.float32).clone())
                obs, reward, done, _ = env.step(zero)
                if not torch.isfinite(obs).all() or not torch.isfinite(reward).all():
                    raise RuntimeError("Non-finite observations or rewards during the startup check.")
                if done.any():
                    raise RuntimeError(f"Early termination during 0.2 s initialization test: step {step}.")
            print("GO2_ZERO_ACTION_PASS base_z=%.4f ball_z=%.4f" % (
                raw.robot.data.root_pos_w[0, 2].item(), raw.ball.data.root_pos_w[0, 2].item()), flush=True)
        reference_obs = torch.stack(reference_obs, dim=0)
        print("GO2_INIT_RUNNER", flush=True)
        if args.milestone_list:
            # RSL-RL 2.3.1 counts 0-based: after learn(n) starting from index s, current_learning_iteration
            # equals s + n - 1 (the last completed update index), and the next learn() would re-run that index.
            # We track completed updates explicitly and set the next index to `completed` before each chunk,
            # so every 0-based update index runs exactly once across chunks.
            runner = OnPolicyRunner(env, runner_config(args.entropy_coef), log_dir=str(out / "run"), device=raw.device)
            warm = None
            if args.resume:
                path = args.resume.resolve()
                if not path.is_file():
                    raise FileNotFoundError(f"Warm-start checkpoint not found: {path}")
                runner.load(str(path), load_optimizer=bool(args.warm_load_optimizer))
                loaded_iter = int(runner.current_learning_iteration)
                std_before = float(runner.alg.policy.std.detach().mean().item())
                if args.reset_noise_std > 0:
                    with torch.no_grad():
                        runner.alg.policy.std.fill_(float(args.reset_noise_std))
                std_after = float(runner.alg.policy.std.detach().mean().item())
                # The v5 run counts its own updates from run_iteration_offset (0 for a fresh v5 run);
                # the loaded index is only recorded. Continuing a previous v5 run passes its completed
                # count as the offset so milestones keep global numbers.
                offset = max(0, int(args.run_iteration_offset))
                runner.current_learning_iteration = offset
                warm = {
                    "source": str(path),
                    "checkpoint_iter_field": loaded_iter,
                    "checkpoint_completed_iterations": loaded_iter + 1,
                    "optimizer_loaded": bool(args.warm_load_optimizer),
                    "noise_std_at_load": round(std_before, 5),
                    "noise_std_after_reset": round(std_after, 5),
                    "run_iteration_offset": offset,
                    "note": ("v5 counts its own PPO updates from run_iteration_offset; the loaded checkpoint's "
                             "iter field is recorded here"),
                }
                print("GO2_WARM_START " + json.dumps(warm), flush=True)
            else:
                offset = 0
            config["warm_start"] = warm
            save_json(out / "config.json", config)
            completed = offset
            start_done = completed
            start = time.monotonic()
            print("GO2_LEARN", flush=True)
            targets = [m for m in args.milestone_list if m > completed]
            if not targets or targets[-1] < args.iterations:
                targets.append(args.iterations)
            summary = None
            for target in targets:
                runner.current_learning_iteration = completed  # next fresh 0-based update index
                chunk = target - completed
                print(f"GO2_CHUNK next_index={completed} chunk={chunk} target_completed={target}", flush=True)
                runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=False)
                native_index = int(runner.current_learning_iteration)
                if native_index != target - 1:
                    raise RuntimeError(
                        f"RSL-RL iteration bookkeeping changed: expected index {target - 1}, got {native_index}")
                completed = target
                elapsed = time.monotonic() - start
                pkg_dir = out / f"iter-{completed:04d}"
                config.setdefault("curriculum_at_export", {})[str(completed)] = raw.curriculum_state()
                summary = export_package(pkg_dir, runner, args, config, reference_obs, completed, start_done, elapsed)
                print("GO2_MILESTONE_EXPORTED " + json.dumps({
                    "dir": pkg_dir.name, "completed_iterations": completed,
                    "native_checkpoint_index": native_index,
                    "seconds_training": round(elapsed, 2)}), flush=True)
            print("GO2_TRAIN_AND_EXPORT_OK " + json.dumps(summary), flush=True)
            return
        runner = OnPolicyRunner(env, runner_config(args.entropy_coef), log_dir=str(out), device=raw.device)
        if args.resume:
            runner.load(str(args.resume.resolve()))
            runner.current_learning_iteration = max(0, int(args.run_iteration_offset))
        start = time.monotonic()
        print("GO2_LEARN", flush=True)
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
        elapsed = time.monotonic() - start
        runner.save(str(out / "policy.pt"))
        actor = copy.deepcopy(runner.alg.policy.actor).cpu().eval()
        if not all(torch.isfinite(t).all().item() for t in actor.parameters()):
            raise RuntimeError("Training produced non-finite weights.")
        print("GO2_CHECKPOINT_SAVED", flush=True)
        diagnostics = []
        home = torch.tensor(HOME, dtype=torch.float32)
        with torch.inference_mode():
            obs, _ = env.reset()
            for step in range(10):
                x = obs[0:1].detach().cpu().clone()
                action = actor(x)
                if not torch.isfinite(action).all():
                    raise RuntimeError("Non-finite diagnostic action.")
                diagnostics.append({"obs": x[0].tolist(), "action": action[0].tolist(),
                                    "command_rad": (home + ACTION_SCALE * action[0].clamp(-1, 1)).tolist()})
                obs, _, _, _ = env.step(runner.alg.policy.act_inference(obs))
        save_json(out / "samples.json", diagnostics)
        dummy = torch.zeros((1, OBS_DIM))
        torch.onnx.export(actor, dummy, str(out / "policy.onnx"), opset_version=17,
                          input_names=["obs"], output_names=["actions"])
        onnx.checker.check_model(str(out / "policy.onnx"))
        summary = {"contract_version": CONTRACT["version"],
                   "iterations_in_this_run": args.iterations,
                   "samples_in_this_run": args.iterations * args.num_envs * runner_config(args.entropy_coef)["num_steps_per_env"],
                   "seconds_training": round(elapsed, 2), "num_envs": args.num_envs, "seed": args.seed,
                   "simulation": "Isaac Lab / PhysX", "deployment": "not evaluated"}
        save_json(out / "summary.json", summary)
        print("GO2_TRAIN_AND_EXPORT_OK " + json.dumps(summary), flush=True)
    except BaseException:
        print("GO2_TRAIN_ERROR", flush=True)
        traceback.print_exc()
        raise
    finally:
        env.close()


if __name__ == "__main__":
    arguments = read_args()
    launcher = AppLauncher(arguments)
    try:
        train(arguments)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        launcher.app.close()
