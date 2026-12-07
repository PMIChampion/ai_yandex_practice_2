"""Headless evaluation of a Practice_1 PandaPickCube policy on ten paired seeds."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile


EPISODES = 10
SUCCESS_DISTANCE_M = 0.05


def _validate_seed(seed):
    if not 0 <= seed <= 2**32 - EPISODES:
        raise ValueError("The evaluation seeds must fit in unsigned 32-bit integers")


def _evaluate(inference, env, policy, horizon, seed):
    """Use the same reset/step/policy path as the course's recorded rollouts."""
    jit_reset = inference.jax.jit(env.reset)
    jit_step = inference.jax.jit(env.step)
    is_dict_obs = isinstance(env.observation_size, dict)
    episodes = []
    for episode_seed in range(seed, seed + EPISODES):
        rng = inference.jax.random.PRNGKey(episode_seed)
        trajectory, reward, lifted, _, distance = inference.rollout_single_episode(
            env, policy, rng, horizon, is_dict_obs, jit_reset, jit_step,
        )
        initial = float(inference._pos_err(trajectory[0]))
        distance = float(distance)  # full precision, *terminal* distance in metres
        if not all(math.isfinite(x) for x in (initial, distance, reward)):
            raise ValueError(f"Non-finite rollout metric for seed {episode_seed}")
        steps = len(trajectory) - 1
        del trajectory  # release full MJX states before collecting the next rollout
        episodes.append({
            "seed": episode_seed,
            "steps": steps,
            "episode_return": float(reward),
            "lifted": bool(lifted),
            "initial_distance_m": initial,
            "final_distance_m": distance,
            "success": distance < SUCCESS_DISTANCE_M,
        })

    successes = sum(ep["success"] for ep in episodes)
    lifts = sum(ep["lifted"] for ep in episodes)
    distance_cm = median(ep["final_distance_m"] for ep in episodes) * 100
    behavior = (
        f"Куб поднялся выше {inference.GRASP_Z_THRESHOLD:.2f} м в {lifts} из {EPISODES} эпизодов. "
        f"В конце {successes} из {EPISODES} эпизодов куб оказался ближе 5 см к цели. "
        f"Медиана конечного расстояния до цели — {distance_cm:.2f} см."
    )
    return {
        "num_episodes": EPISODES, "successes": successes,
        "success_rate": successes / EPISODES, "success_distance_m": SUCCESS_DISTANCE_M,
        "lift_threshold_z_m": float(inference.GRASP_Z_THRESHOLD),
        "behavior": behavior, "episodes": episodes,
    }


def _worker(upstream, checkpoint, seed):
    # The worker is a fresh Python process: the course imports config/device_utils
    # by their top-level names and must not reuse modules of a different project.
    sys.path.insert(0, str(upstream))
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import inference

    inference.torch.manual_seed(seed)
    device = inference.default_torch_device()
    # Playground hands JAX observations directly to Torch (DLPack). On macOS
    # the standard CPU JAX build cannot exchange device tensors with MPS.
    if device == "mps":
        device = "cpu"
    runner = inference.build_runner(str(checkpoint), device)
    policy = runner.get_inference_policy(device=device)
    # Every checkpoint is evaluated in the same default environment (no training
    # reward overrides). Success is geometric and uses the last state in each run.
    cfg = inference.registry.get_default_config(inference.ENV_NAME)
    inference.apply_mjx_overrides_to_playground_cfg(cfg)
    env = inference.registry.load(inference.ENV_NAME, config=cfg)
    return _evaluate(inference, env, policy, cfg.episode_length, seed)


def run_evaluation(upstream: Path, run_dir: Path, *, checkpoint: Path, seed: int) -> dict:
    """Save evaluation.json atomically after ten complete episodes and return its data."""
    _validate_seed(seed)
    upstream = Path(upstream).resolve()
    run_dir = Path(run_dir).resolve()
    checkpoint = Path(checkpoint).resolve()
    for required in (upstream / "inference.py", checkpoint):
        if not required.is_file():
            raise FileNotFoundError(required)
    run_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=run_dir) as tmp:
        output = Path(tmp) / "evaluation.json"
        subprocess.run([
            sys.executable, str(Path(__file__).resolve()),
            "--upstream", str(upstream), "--checkpoint", str(checkpoint),
            "--seed", str(seed), "--output", str(output),
        ], check=True)
        data = json.loads(output.read_text(encoding="utf-8"))
        os.replace(output, run_dir / "evaluation.json")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _validate_seed(args.seed)
    metrics = _worker(args.upstream.resolve(), args.checkpoint.resolve(), args.seed)
    args.output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
                           + "\n", encoding="utf-8")
