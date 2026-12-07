"""Обучение PPO в PandaPickCube на конфигурации и обёртке из Practice_1."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path


REWARD_COMPONENTS = {"gripper_box", "box_target", "no_floor_collision", "robot_target_qpos"}


def _validate(num_envs, max_iters, seed, reward):
    if any(type(n) is not int or n < 1 for n in (num_envs, max_iters)):
        raise ValueError("num_envs и max_iters должны быть положительными целыми числами")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed должен быть целым числом от 0 до 2**32 − 1")
    if len(reward) > 1 or not set(reward).issubset(REWARD_COMPONENTS):
        raise ValueError("В опыте разрешено изменить один из четырёх весов награды")
    if any(type(weight) not in (int, float) or not math.isfinite(weight) for weight in reward.values()):
        raise ValueError("Вес награды должен быть конечным числом")


def _train_worker(upstream: Path, log_dir: Path):
    # В отдельном процессе импортируется именно config.py выбранной версии курса.
    sys.path.insert(0, str(upstream))
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import numpy as np
    import train as course

    plan = json.loads((log_dir / "parameters.json").read_text(encoding="utf-8"))
    seed = plan["seed"]
    random.seed(seed)
    np.random.seed(seed)
    course.torch.manual_seed(seed)
    device = course.default_torch_device()
    # На Apple Silicon JAX в окружении курса возвращает CPU-тензоры через DLPack.
    if device == "mps":
        device = "cpu"
    env_cfg = course.registry.get_default_config(course.ENV_NAME)
    course.apply_mjx_overrides_to_playground_cfg(env_cfg)
    scales = env_cfg.reward_config.scales
    for key, weight in plan["reward"].items():
        if key not in scales:
            raise KeyError(f"В конфигурации среды отсутствует компонента {key}")
        scales[key] = float(weight)
    raw_env = course.registry.load(course.ENV_NAME, config=env_cfg)
    env = course.wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=plan["num_envs"],
        seed=seed,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=course.rslrl_brax_wrapper_jax_device_rank(device),
    )
    env.device = course.torch.device(device)
    env.cfg = {}  # Интерфейс логгера из официального train.py.
    config = course.build_runner_cfg(raw_env.observation_size)
    config.update(seed=seed, max_iterations=plan["max_iters"], save_interval=50)
    (log_dir / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    packages = ("playground", "jax", "jaxlib", "mujoco", "mujoco-mjx", "rsl-rl-lib", "torch", "numpy")
    versions = {dist.metadata["Name"].lower().replace("_", "-"): dist.version
                for dist in importlib.metadata.distributions()
                if dist.metadata.get("Name", "").lower().replace("_", "-") in packages}
    (log_dir / "environment.json").write_text(
        json.dumps({"env": course.ENV_NAME, "device": device, "reward_scales": scales.to_dict(),
                    "python": sys.version.split()[0], "packages": versions},
                   indent=2, default=str), encoding="utf-8"
    )
    runner = course.OnPolicyRunner(env, config, str(log_dir), device=device)
    start = time.perf_counter()
    runner.learn(num_learning_iterations=plan["max_iters"], init_at_random_ep_len=False)
    elapsed = time.perf_counter() - start
    writer = getattr(getattr(runner, "logger", None), "writer", None)
    if callable(getattr(writer, "flush", None)):
        writer.flush()
    (log_dir / "duration.json").write_text(json.dumps({"seconds": elapsed}), encoding="utf-8")


def _training_result(run_dir, max_iters, events):
    log_dir = run_dir / "ppo"
    # RSL-RL начинает нумерацию итераций с нуля при обучении с нуля.
    last_step = max_iters - 1
    checkpoint = log_dir / f"model_{last_step}.pt"
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise RuntimeError(f"Нет конечного чекпоинта {checkpoint}")
    tags = events.Tags().get("scalars", [])
    for tag in ("Train/mean_reward", "Training/mean_reward"):
        if tag in tags:
            break
    else:
        raise RuntimeError("В TensorBoard нет mean_reward. Проверьте, завершился ли хотя бы один эпизод.")
    curve = sorted(events.Scalars(tag), key=lambda point: point.step)
    if not curve or curve[-1].step != last_step or not math.isfinite(curve[-1].value):
        raise RuntimeError(f"Для последней итерации {last_step} нет конечного значения mean_reward")
    with (log_dir / "reward_curve.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["iteration", "mean_reward"])
        writer.writerows((point.step, point.value) for point in curve)
    seconds = json.loads((log_dir / "duration.json").read_text(encoding="utf-8"))["seconds"]
    return {
        "mean_reward": curve[-1].value,
        "seconds": seconds,
        "checkpoint": checkpoint.relative_to(run_dir).as_posix(),
        "iteration": last_step,
        "tensorboard_tag": tag,
    }


def run_training(upstream: Path, run_dir: Path, *, num_envs: int, max_iters: int,
                 seed: int, reward: dict[str, float]) -> dict:
    """Запускает один опыт с нуля и возвращает метрики и путь к последним весам."""
    _validate(num_envs, max_iters, seed, reward)
    upstream = Path(upstream).resolve()
    run_dir = Path(run_dir).resolve()
    for name in ("config.py", "train.py", "device_utils.py"):
        if not (upstream / name).is_file():
            raise FileNotFoundError(upstream / name)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    log_dir = run_dir / "ppo"
    log_dir.mkdir(parents=True, exist_ok=False)
    plan = dict(num_envs=num_envs, max_iters=max_iters, seed=seed, reward=reward)
    (log_dir / "parameters.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    log_path = run_dir / "train.log"
    print(f"Ход обучения: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), str(upstream), str(log_dir)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
        ) as worker:
            for line in worker.stdout:
                log.write(line)
                iteration = re.search(r"Learning iteration\s+(\d+)", line, re.IGNORECASE)
                if iteration:
                    log.flush()
                    if int(iteration.group(1)) % 25 == 0:
                        print(iteration.group(0), flush=True)
    if worker.returncode:
        raise RuntimeError(f"Обучение завершилось с кодом {worker.returncode}. Подробности в {log_path}")
    events = EventAccumulator(str(log_dir), size_guidance={"scalars": 0}).Reload()
    return _training_result(run_dir, max_iters, events)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Для запуска используйте CLI практики, описанный в README.md")
    _train_worker(Path(sys.argv[1]), Path(sys.argv[2]))
