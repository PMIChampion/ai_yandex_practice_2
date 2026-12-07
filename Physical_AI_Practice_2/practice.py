"""План, запуск и сравнение пяти экспериментов с PPO на PandaPickCube."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVISION = "70ea0fe0e039846126bd0f87f38738b710a0d515"
SOURCE_HASHES = {
    "train.py": "d131ea352507403e2eb33cd0d630ee597b899fca6686d9b0e12ee4b5bae78205",
    "inference.py": "ae88385e6d9a40ce9ad8d291f1ad7fa04738bcc6efd3ced686223e7b74d978e0",
    "config.py": "2ce4c1b5396792d4cd2ca57ef2904e0f177954172bb7f28a338b161f630384a7",
    "device_utils.py": "90f401c3811df00a1c7178d894e34f31fd43328ab75b48bb546d7f02636887de",
}
NAMES = ("baseline", "half_iterations", "box_target_strong", "qpos_strong", "box_target_weak")


def experiments(num_envs=4096, max_iters=1001, seed=1, eval_seed=42):
    if num_envs < 1 or max_iters < 2:
        raise ValueError("Нужно минимум две итерации и хотя бы одна параллельная среда.")
    if not (0 <= seed < 2**32 and 0 <= eval_seed <= 2**32 - 10):
        raise ValueError("Семена должны помещаться в uint32, включая все 10 эпизодов.")
    cases = [
        ("baseline", max_iters, {}, "Настройки курса",
         "Измеряем исходную награду и число доставок для последующих сравнений."),
        ("half_iterations", max_iters // 2, {}, f"max_iters: {max_iters} → {max_iters // 2}",
         "При меньшем бюджете ожидаем более короткое обучение и меньшую награду; число доставок может упасть, если политика ещё улучшалась."),
        ("box_target_strong", max_iters, {"box_target": 40.0}, "env_cfg.reward_config.scales.box_target = 40.0",
         "Дополнительная награда за приближение куба к цели может повысить итоговую награду и сохранить или увеличить число доставок."),
        ("qpos_strong", max_iters, {"robot_target_qpos": 30.0}, "env_cfg.reward_config.scales.robot_target_qpos = 30.0",
         "Высокая награда за близость суставов к стартовой позе может увеличить mean_reward, а число доставок уменьшить."),
        ("box_target_weak", max_iters, {"box_target": 4.0}, "env_cfg.reward_config.scales.box_target = 4.0",
         "Если снизить вес box_target с 8 до 4, ожидаем меньший финальный mean_reward и меньше успешных доставок из 10: после контакта с кубом стимул переносить его к цели ослабевает."),
    ]
    rows = []
    for name, iters, reward, change, hypothesis in cases:
        command = ["python", "practice.py", "run", "--only", name, "--num-envs", str(num_envs),
                   "--max-iters", str(max_iters), "--seed", str(seed), "--eval-seed", str(eval_seed)]
        rows.append(dict(name=name, change=change, hypothesis=hypothesis, command=shlex.join(command),
                         settings=dict(num_envs=num_envs, max_iters=iters, reward=reward, seed=seed, eval_seed=eval_seed)))
    return rows


def write_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    os.replace(handle.name, path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_source(upstream):
    for name, expected in SOURCE_HASHES.items():
        path = upstream / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Исходник {path} отсутствует или отличается от ревизии {REVISION}. См. README.")


def validate_episodes(evaluation, first_seed):
    episodes = evaluation["episodes"]
    if [ep["seed"] for ep in episodes] != list(range(first_seed, first_seed + 10)):
        raise ValueError("Ожидались десять последовательных, одинаковых для всех моделей начальных состояний.")
    for ep in episodes:
        d = ep["final_distance_m"]
        if not math.isfinite(d) or d < 0 or ep["success"] is not (d < 0.05):
            raise ValueError(f"Неверный результат эпизода с seed={ep['seed']}")


def run_experiment(item, upstream, run_dir):
    from training import run_training
    from evaluation import run_evaluation

    run_dir.mkdir(exist_ok=True)
    result_file = run_dir / "result.json"
    cfg = item["settings"]
    if result_file.exists():
        result = load_json(result_file)
        if result["settings"] != cfg or result["experiment"] != item["name"]:
            raise ValueError(f"В {run_dir} уже есть результат для другой конфигурации.")
        validate_episodes(result["evaluation"], cfg["eval_seed"])
        print(f"{item['name']}: десять эпизодов уже сохранены.", flush=True)
        return
    trained_file = run_dir / "training.json"
    if trained_file.exists():
        training = load_json(trained_file)
        if training.get("settings") != cfg or training.get("experiment") != item["name"]:
            raise ValueError(f"В {run_dir} сохранены веса другого опыта или конфигурации.")
    else:
        # После сбоя начинается чистая попытка, старые веса и логи сохраняются.
        attempt = Path(tempfile.mkdtemp(prefix="train-", dir=run_dir))
        training = run_training(upstream, attempt, num_envs=cfg["num_envs"], max_iters=cfg["max_iters"],
                                seed=cfg["seed"], reward=cfg["reward"])
        training["checkpoint"] = str(attempt.relative_to(run_dir) / training["checkpoint"])
        training.update(experiment=item["name"], settings=cfg)
        if not math.isfinite(training["mean_reward"]) or not math.isfinite(training["seconds"]) or training["seconds"] < 0:
            raise ValueError("В журнале обучения нет валидной финальной награды или длительности.")
        if not (run_dir / training["checkpoint"]).is_file():
            raise FileNotFoundError(training["checkpoint"])
        # Небольшие первичные данные сохраняются рядом с отчётом даже без весов.
        for file in ("reward_curve.csv", "config.json", "environment.json", "parameters.json"):
            shutil.copyfile(attempt / "ppo" / file, run_dir / file)
        write_json(trained_file, training)
    checkpoint = run_dir / training["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Для инференса нужен сохранённый чекпоинт {checkpoint}.")
    evaluation = run_evaluation(upstream, run_dir, checkpoint=checkpoint, seed=cfg["eval_seed"])
    validate_episodes(evaluation, cfg["eval_seed"])
    write_json(result_file, dict(experiment=item["name"], settings=cfg, upstream_revision=REVISION,
                                 training=training, evaluation=evaluation))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "run", "report"):
        p = subs.add_parser(action)
        if action in ("plan", "run"):
            p.add_argument("--num-envs", type=int, default=4096)
            p.add_argument("--max-iters", type=int, default=1001, help="Бюджет baseline; для half_iterations делится на два")
            p.add_argument("--seed", type=int, default=1)
            p.add_argument("--eval-seed", type=int, default=42)
        if action in ("run", "report"):
            p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
            p.add_argument("--output-dir", type=Path, default=ROOT / "reports")
        if action == "run":
            p.add_argument("--upstream", type=Path, default=ROOT / ".course")
            p.add_argument("--only", choices=NAMES)
    args = parser.parse_args(argv)
    if args.action == "plan":
        print(json.dumps(experiments(args.num_envs, args.max_iters, args.seed, args.eval_seed), ensure_ascii=False, indent=2))
        return
    from report import write_report
    results = args.runs_dir.resolve()
    reports = args.output_dir.resolve()
    plan_path = results / "plan.json"
    if args.action == "report":
        rows = load_json(plan_path)["experiments"] if plan_path.is_file() else experiments()
        write_report(results, reports, rows)
        return
    import fcntl  # Обучение и файловая блокировка работают в Linux, Colab и macOS.
    upstream = args.upstream.resolve()
    verify_source(upstream)
    results.mkdir(parents=True, exist_ok=True)
    rows = experiments(args.num_envs, args.max_iters, args.seed, args.eval_seed)
    plan = {"upstream_revision": REVISION, "experiments": rows}
    with (results / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Другой процесс уже работает с этой папкой результатов.\n")
        if plan_path.exists() and load_json(plan_path) != plan:
            parser.exit(1, "Настройки отличаются от сохранённого плана. Выберите отдельную --runs-dir и --output-dir.\n")
        write_json(plan_path, plan)
        write_report(results, reports, rows)
        for row in rows:
            if args.only is None or row["name"] == args.only:
                print(f"Эксперимент {row['name']}", flush=True)
                try:
                    run_experiment(row, upstream, results / row["name"])
                finally:
                    write_report(results, reports, rows)


if __name__ == "__main__":
    main()
