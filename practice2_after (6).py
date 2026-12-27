"""Ячейки для продолжения практики № 2 после обучения baseline в Colab."""

import ast
import csv
import json
import os
import re
import subprocess
from pathlib import Path

REVISION = "70ea0fe0e039846126bd0f87f38738b710a0d515"
SOURCE = "https://git@git.sourcecraft.dev/practicum/ap-physicalai-1.git"
METRIC = "Train/mean_reward"
RESULT_FILE = "practice2_run_metrics.json"
SETS = {
    "baseline": None,
    "max_iters_500": None,
    "box_target_strong": ("box_target", 40.0),
    "qpos_strong": ("robot_target_qpos", 30.0),
    "box_target_weak": ("box_target", 4.0),
}


class Practice:
    def __init__(self):
        self.home = Path("/content")
        self.root = self.home / "drive/MyDrive/Physical_AI_Practice_2"
        self.logs = self.root / "logs"
        self.baseline = self.logs / "baseline"
        self.interpreter = self.home / "panda-colab-python312/bin/python"
        self.upstream = self.home / "ap-physicalai-1-eval"
        self.env = {**os.environ, "MUJOCO_GL": "egl", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
        self.env.pop("PYTHONPATH", None)
        self.env.pop("PYTHONHOME", None)

        saved_source = self.baseline / "baseline_train.py"
        source = saved_source if saved_source.is_file() else self.home / "panda_course_train.py"
        self.source = source.read_text(encoding="utf-8")
        keys = {"NUM_ENVS", "MAX_ITERS", "SEED", "EXP_NAME", "RESUME"}
        self.settings = {}
        for node in ast.parse(self.source).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in keys:
                    self.settings[target.id] = ast.literal_eval(node.value)
        if self.settings.keys() != keys:
            raise ValueError(f"В {source} не найдены параметры исходной ячейки обучения.")
        if self.settings["EXP_NAME"] != "baseline" or self.settings["RESUME"] is not None:
            raise ValueError("Для сравнения нужен исходный скрипт baseline с EXP_NAME='baseline' и RESUME=None.")
        config = json.loads((self.baseline / "config.json").read_text())
        self.base_iterations = config["max_iterations"]
        if (self.base_iterations != self.settings["MAX_ITERS"]
                or self.settings["SEED"] != config["seed"]):
            raise ValueError("Скрипт baseline и сохранённая конфигурация обучения различаются.")
        self.checkpoint(self.baseline, self.base_iterations)
        if not self.interpreter.is_file():
            raise FileNotFoundError("В этой среде выполни ячейку установки Python из train-2-fixed.ipynb.")
        if not saved_source.exists():
            saved_source.write_text(self.source, encoding="utf-8")
        print(f"Baseline готов. Сред: {self.settings['NUM_ENVS']}, итераций: {self.base_iterations}.")

    @staticmethod
    def checkpoint(folder, iterations):
        path = folder / f"model_{iterations - 1}.pt"
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Финальный чекпоинт ещё не готов: {path}")
        return path

    def _ensure_source(self):
        if not self.upstream.exists():
            subprocess.run(
                ["git", "clone", "--quiet", SOURCE, str(self.upstream)], check=True,
                env={**self.env, "GIT_TERMINAL_PROMPT": "0"},
            )
        subprocess.run(
            ["git", "-C", str(self.upstream), "checkout", "--quiet", "--detach", REVISION],
            env=self.env, check=True,
        )

    def _script(self, name, actual_name, iterations, resume=None):
        source = self.source
        changes = {}
        if name == "max_iters_500":
            changes["MAX_ITERS"] = iterations
        changes["EXP_NAME"] = actual_name
        if resume:
            changes["RESUME"] = str(self.root / resume["checkpoint"])
        for key, value in changes.items():
            source, found = re.subn(rf"^{key}\s*=.*$", f"{key} = {value!r}", source, flags=re.MULTILINE)
            if found != 1:
                raise ValueError(f"Не удалось однозначно изменить {key}.")
        reward = SETS[name]
        if reward:
            anchor = "raw_env = registry.load(ENV_NAME, config=env_cfg)"
            if source.count(anchor) != 1:
                raise ValueError("Перед созданием среды не найдено место для изменения веса.")
            key, weight = reward
            source = source.replace(anchor, f"env_cfg.reward_config.scales.{key} = {weight}\n{anchor}")
        if resume:
            load = "    runner.load(args.resume)"
            budget = "num_learning_iterations=args.max_iters"
            if source.count(load) != 1 or source.count(budget) != 1:
                raise ValueError("Не удалось найти загрузку чекпоинта и границу обучения.")
            start = resume["iteration"] + 1
            source = source.replace(load, (
                "    runner.load(args.resume, map_location=device)\n"
                f"    if runner.current_learning_iteration != {resume['iteration']}:\n"
                "        raise ValueError('Номер итерации в чекпоинте не совпадает с именем файла.')\n"
                "    runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]['lr']\n"
                f"    runner.current_learning_iteration = {start}"
            ))
            source = source.replace(budget, budget + " - runner.current_learning_iteration")
        ast.parse(source)
        return source

    def _resume_metadata(self, name, iterations, resume_from, checkpoint_iteration):
        if (Path(resume_from).name != resume_from
                or not re.fullmatch(rf"{re.escape(name)}(?:_attempt_\d+)?", resume_from)):
            raise ValueError("Укажи название предыдущей папки этого же эксперимента в logs/.")
        previous = self.logs / resume_from
        if (previous / "resume.json").exists():
            raise ValueError("Для повтора укажи исходную попытку, с которой начал возобновление.")
        expected = self._script(name, resume_from, iterations)
        if (previous / "train_experiment.py").read_text(encoding="utf-8") != expected:
            raise ValueError("Предыдущая попытка отличается от текущей конфигурации.")
        candidates = {}
        for path in previous.glob("model_*.pt"):
            matches = re.fullmatch(r"model_(\d+)\.pt", path.name)
            if matches and path.stat().st_size:
                candidates[int(matches[1])] = path
        if checkpoint_iteration is None and candidates:
            checkpoint_iteration = max(candidates)
        if checkpoint_iteration not in candidates or not 0 <= checkpoint_iteration < iterations - 1:
            raise ValueError(f"В {previous} не найден промежуточный чекпоинт. Доступны: {sorted(candidates)}")
        elapsed = re.findall(
            r"Time elapsed:\s*(\d+):(\d{2}):(\d{2})",
            (previous / "training_console.log").read_text(encoding="utf-8"),
        )
        if not elapsed:
            raise ValueError(f"В журнале попытки нет строки Time elapsed: {previous}")
        hours, minutes, seconds = map(int, elapsed[-1])
        return {
            "checkpoint": str(candidates[checkpoint_iteration].relative_to(self.root)),
            "iteration": checkpoint_iteration,
            "previous_attempt_seconds": hours * 3600 + minutes * 60 + seconds,
        }

    def _stream(self, command, log_path, training=False):
        with log_path.open("w", encoding="utf-8") as log:
            with subprocess.Popen(
                command, cwd=self.root, env=self.env, text=True, encoding="utf-8",
                errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            ) as process:
                for line in process.stdout:
                    log.write(line)
                    step = re.search(r"Learning iteration\s+(\d+)", line)
                    if step:
                        log.flush()
                    if not training or (step and int(step.group(1)) % 25 == 0) or "Обучение завершено" in line:
                        print(line.rstrip(), flush=True)
                status = process.wait()
        if status:
            print("\n".join(log_path.read_text(encoding="utf-8").splitlines()[-18:]))
            raise RuntimeError(f"Процесс завершился с кодом {status}. Журнал: {log_path}")

    def _scalar_points(self, folder):
        reader = """
import json
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
events = EventAccumulator(sys.argv[1], size_guidance={"scalars": 0}).Reload()
print(json.dumps([[p.step, p.value] for p in events.Scalars(sys.argv[2])]))
"""
        out = subprocess.check_output(
            [str(self.interpreter), "-I", "-c", reader, str(folder), METRIC], env=self.env, text=True,
        )
        return dict(json.loads(out))

    def _curve(self, folder, final_iteration, resume=None):
        samples = self._scalar_points(folder)
        if resume:
            source = (self.root / resume["checkpoint"]).parent
            original = self._scalar_points(source)
            boundary = resume["iteration"]
            samples = {
                **{step: value for step, value in original.items() if step <= boundary},
                **{step: value for step, value in samples.items() if step > boundary},
            }
        points = sorted(samples.items())
        if not points or points[-1][0] != final_iteration:
            raise ValueError(f"В TensorBoard нет финальной точки на итерации {final_iteration}: {folder}")
        with (folder / "reward_curve.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("iteration", "mean_reward"))
            writer.writerows(points)
        return points

    @staticmethod
    def _plot(curve, name, file):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 3.5))
        x, y = zip(*curve)
        ax.plot(x, y)
        ax.set(title=name, xlabel="Итерация", ylabel="Средняя награда")
        ax.grid(alpha=0.25)
        fig.savefig(file, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _evaluate(self, name, folder, iterations, seconds):
        metrics_path = folder / RESULT_FILE
        if metrics_path.exists():
            return json.loads(metrics_path.read_text())
        checkpoint = self.checkpoint(folder, iterations)
        resume_path = folder / "resume.json"
        resume = json.loads(resume_path.read_text()) if resume_path.is_file() else None
        self._ensure_source()
        evaluation_log = folder / "evaluation.log"
        self._stream([
            str(self.interpreter), "-u", str(self.upstream / "inference.py"),
            "--checkpoint", str(checkpoint), "--device", "cuda:0", "--seed", "42",
            "--episodes", "10", "--record", str(folder / "evaluation.mp4"),
        ], evaluation_log)
        match = re.search(
            r"Итого:\s*захватов\s*(\d+)/10,\s*success rate\s*=\s*(\d+)/10",
            evaluation_log.read_text(encoding="utf-8"),
        )
        if not match:
            raise ValueError(f"В {evaluation_log} отсутствует итог по 10 эпизодам.")
        lifts, successes = map(int, match.groups())
        curve = self._curve(folder, iterations - 1, resume)
        self._plot(curve, name, folder / "reward_curve.png")
        override = SETS[name]
        script_name = "baseline_train.py" if name == "baseline" else "train_experiment.py"
        change = (
            f"MAX_ITERS: {self.base_iterations} → {iterations}" if name == "max_iters_500"
            else f"{override[0]} = {override[1]}" if override else "Исходная конфигурация"
        )
        result = {
            "experiment": name, "change": change, "num_envs": self.settings["NUM_ENVS"],
            "command": f"{self.interpreter} -u {folder / script_name}",
            "iterations": iterations, "train_seed": self.settings["SEED"], "eval_seed": 42,
            "mean_reward": curve[-1][1], "successes": successes, "sr_percent": successes * 10,
            "training_seconds": seconds, "lifted_out_of_10": lifts,
            "observation": f"Куб поднят выше 0,20 м в {lifts}/10 эпизодов, доставлен к цели в {successes}/10.",
            "experiment_folder": str(folder.relative_to(self.root)),
        }
        if resume:
            result.update(
                resumed_from=resume["checkpoint"],
                resumed_after_iteration=resume["iteration"],
                previous_attempt_seconds=resume["previous_attempt_seconds"],
                continuation_seconds=seconds,
                training_seconds=seconds + resume["previous_attempt_seconds"],
            )
        temp = metrics_path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        temp.replace(metrics_path)
        self._table()
        return result

    def baseline_results(self, training_seconds=None):
        folder = self.baseline
        previous = folder / RESULT_FILE
        if previous.is_file():
            return json.loads(previous.read_text())
        timing = folder / "practice_training_seconds.txt"
        if not timing.exists():
            earlier = folder / "practice_metrics.json"
            if training_seconds is None and earlier.is_file():
                training_seconds = json.loads(earlier.read_text()).get("training_seconds")
            if training_seconds is None:
                training_seconds = input("Введи секунды из «Обучение завершено за … с» для baseline: ")
            seconds = float(str(training_seconds).strip().replace(",", "."))
            if not 0 < seconds < float("inf"):
                raise ValueError("Время обучения должно быть положительным числом.")
            timing.write_text(str(seconds), encoding="utf-8")
        return self._evaluate("baseline", folder, self.base_iterations, float(timing.read_text()))

    def run(self, name, *, resume_from=None, checkpoint_iteration=None):
        if name not in SETS or name == "baseline":
            raise ValueError("Выбери один из четырёх вариантов эксперимента.")
        iterations = self.base_iterations // 2 if name == "max_iters_500" else self.base_iterations
        attempts = [self.logs / name] + sorted(self.logs.glob(f"{name}_attempt_*"))
        for folder in attempts:
            completed = folder / RESULT_FILE
            if completed.is_file():
                return json.loads(completed.read_text())
            training_log = folder / "training_console.log"
            if (folder / f"model_{iterations - 1}.pt").is_file() and training_log.is_file():
                duration = re.search(r"Обучение завершено за\s+([\d.]+)\s+с", training_log.read_text())
                if duration:
                    return self._evaluate(name, folder, iterations, float(duration.group(1)))

        if checkpoint_iteration is not None and resume_from is None:
            raise ValueError("Для выбора итерации укажи исходную папку в resume_from.")
        resume = (
            self._resume_metadata(name, iterations, resume_from, checkpoint_iteration)
            if resume_from is not None else None
        )
        folder = self.logs / name
        attempt = 2
        while folder.exists():
            folder = self.logs / f"{name}_attempt_{attempt}"
            attempt += 1
        folder.mkdir(parents=True)
        script = folder / "train_experiment.py"
        script.write_text(self._script(name, folder.name, iterations, resume), encoding="utf-8")
        if resume:
            (folder / "resume.json").write_text(json.dumps(resume, indent=2), encoding="utf-8")
            print(f"Возобновление после итерации {resume['iteration']}: {resume['checkpoint']}", flush=True)
        training_log = folder / "training_console.log"
        print(f"Старт {name}: {iterations} итераций, логи в {folder}", flush=True)
        self._stream([str(self.interpreter), "-I", "-u", str(script)], training_log, training=True)
        duration = re.search(r"Обучение завершено за\s+([\d.]+)\s+с", training_log.read_text())
        if not duration:
            raise RuntimeError(f"В журнале обучения нет длительности: {training_log}")
        return self._evaluate(name, folder, iterations, float(duration.group(1)))

    def _table(self):
        import pandas as pd

        rows = [json.loads(p.read_text()) for p in sorted(self.logs.glob(f"*/{RESULT_FILE}"))]
        if not rows:
            raise ValueError("Сначала выполни оценку baseline.")
        table = pd.DataFrame(rows).drop_duplicates("experiment", keep="last")
        table["order"] = table["experiment"].map({name: i for i, name in enumerate(SETS)})
        table.sort_values("order", inplace=True)
        table.drop(columns="order", inplace=True)
        baseline = table.loc[table["experiment"].eq("baseline")]
        if not baseline.empty:
            table["delta_mean_reward"] = table["mean_reward"] - baseline.iloc[0]["mean_reward"]
            table["delta_sr_pp"] = table["sr_percent"] - baseline.iloc[0]["sr_percent"]
        table.to_csv(self.root / "practice2_summary.csv", index=False, encoding="utf-8-sig")
        return table

    def report(self):
        import matplotlib.pyplot as plt
        import pandas as pd

        table = self._table()
        fig, ax = plt.subplots(figsize=(9, 4))
        for row in table.itertuples():
            samples = pd.read_csv(self.root / row.experiment_folder / "reward_curve.csv")
            ax.plot(samples["iteration"], samples["mean_reward"], label=row.experiment)
        ax.set(xlabel="Итерация обучения", ylabel="Средняя награда")
        ax.legend()
        fig.savefig(self.root / "practice2_reward_curves.png", dpi=150, bbox_inches="tight")
        plt.show()
        return table


def prepare_practice():
    """Подключает завершившийся baseline в той же среде Colab."""
    return Practice()
