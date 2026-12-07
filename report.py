"""Сводка обучения и оценки по сохранённым результатам практики."""

import csv
import json
import math
from pathlib import Path
from statistics import mean

from curves import write_curve_comparison


SUMMARY_COLUMNS = (
    "experiment", "status", "change", "command", "mean_reward", "successes", "episodes",
    "success_rate_pct", "mean_final_distance_m", "training_seconds",
    "delta_reward", "delta_success_rate_pp", "delta_seconds", "behavior",
)
EPISODE_COLUMNS = ("experiment", "seed", "final_distance_m", "success")
GUIDED_RUNS = ("half_iterations", "box_target_strong", "qpos_strong")


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Ожидалось конечное число, получено {value!r}")
    return value


def _read_record(path, experiment):
    record = json.loads(path.read_text(encoding="utf-8"))
    if "experiment" in record and record["experiment"] != experiment["name"]:
        raise ValueError(f"{path}: имя эксперимента не совпадает с именем каталога")
    if "settings" in experiment and "settings" in record and experiment["settings"] != record["settings"]:
        raise ValueError(f"{path}: настройки эксперимента отличаются от плана")
    return record


def _training_metrics(training):
    seconds = _number(training["seconds"])
    if seconds < 0:
        raise ValueError("Время обучения должно быть неотрицательным")
    return {"mean_reward": _number(training["mean_reward"]), "training_seconds": seconds}


def _evaluation_metrics(path, evaluation):
    episodes = evaluation["episodes"]
    if len(episodes) != 10 or len({e["seed"] for e in episodes}) != 10:
        raise ValueError(f"{path}: требуется оценка на десяти разных seed")
    for episode in episodes:
        if type(episode["seed"]) is not int or type(episode["success"]) is not bool:
            raise ValueError(f"{path}: проверьте seed и success в записи эпизода")
        distance = _number(episode["final_distance_m"])
        if distance < 0:
            raise ValueError(f"{path}: расстояние должно быть неотрицательным")
        if episode["success"] != (distance < 0.05):
            raise ValueError(f"{path}: успех требует конечного расстояния строго меньше 0.05 м")
    successes = sum(e["success"] for e in episodes)
    return {
        "successes": successes,
        "episodes": len(episodes),
        "success_rate_pct": 100 * successes / len(episodes),
        "mean_final_distance_m": mean(e["final_distance_m"] for e in episodes),
    }


def _write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _show(row, key, *, signed=False):
    if key not in row:
        return "—"
    return format(row[key], "+.6g" if signed else ".6g")


def _largest_change(rows, metric, label, unit):
    largest = max(abs(rows[name][metric]) for name in GUIDED_RUNS)
    if largest == 0:
        return f"Во всех трёх модификациях {label} совпадает с baseline."
    leaders = [
        f"`{name}` ({rows[name][metric]:+.6g}{unit})"
        for name in GUIDED_RUNS if math.isclose(abs(rows[name][metric]), largest, rel_tol=1e-12)
    ]
    return f"Наибольшее по модулю изменение {label} относительно baseline у " + ", ".join(leaders) + "."


def _guided_conclusion(rows):
    missing = [name for name in ("baseline", *GUIDED_RUNS) if "successes" not in rows.get(name, {})]
    if missing:
        names = ", ".join(f"`{name}`" for name in missing)
        return f"Для общего вывода нужны обучение и оценка на десяти эпизодах для {names}."
    baseline = rows["baseline"]
    short, target, posture = (rows[name] for name in GUIDED_RUNS)
    return " ".join([
        _largest_change(rows, "delta_success_rate_pp", "SR", " п. п."),
        _largest_change(rows, "delta_reward", "mean_reward", ""),
        f"При половинном числе итераций объём собранного опыта уменьшился примерно вдвое при той же функции награды: "
        f"получили {short['successes']}/10 доставок против {baseline['successes']}/10 у baseline, "
        f"mean_reward изменился с {baseline['mean_reward']:.6g} до {short['mean_reward']:.6g}.",
        f"Усиление награды за близость куба к цели дало {target['successes']}/10 доставок "
        f"при mean_reward {target['mean_reward']:.6g}, а усиление награды за близость суставов к стартовой позе "
        f"дало {posture['successes']}/10 при mean_reward {posture['mean_reward']:.6g}.",
        "При смене весов меняется шкала награды даже для одной траектории, поэтому о качестве доставки "
        "судим по SR на общих начальных состояниях и конечному расстоянию до цели.",
    ])


def _cell(value):
    return " ".join(str(value).splitlines()).replace("|", "\\|")


def write_report(results_dir: Path, output_dir: Path, experiments: list[dict]) -> None:
    """Записать report.md, summary.csv и episodes.csv, включая незапущенные варианты."""
    rows = {}
    runs = {}
    episode_rows = []
    common_seeds = None
    for experiment in experiments:
        name = experiment["name"]
        row = {"experiment": name, "change": experiment["change"], "command": experiment["command"],
               "status": "нет результата"}
        path = results_dir / name / "result.json"
        training_path = path.with_name("training.json")
        if path.is_file():
            result = _read_record(path, experiment)
            if result.get("experiment") != name:
                raise ValueError(f"{path}: неверное или отсутствующее имя эксперимента")
            runs[name] = result
            row.update(_training_metrics(result["training"]))
            row.update(_evaluation_metrics(path, result["evaluation"]),
                       behavior=result["evaluation"]["behavior"], status="завершён")
            episodes = result["evaluation"]["episodes"]
            seeds = {ep["seed"] for ep in episodes}
            requested_seed = experiment.get("settings", {}).get("eval_seed")
            if requested_seed is not None and seeds != set(range(requested_seed, requested_seed + 10)):
                raise ValueError(f"{path}: набор seed отличается от плана оценки")
            if common_seeds is not None and common_seeds != seeds:
                raise ValueError(f"{path}: для сравнения нужен одинаковый набор seed")
            common_seeds = seeds
            for episode in episodes:
                episode_rows.append({
                    "experiment": name,
                    "seed": episode["seed"],
                    "final_distance_m": episode["final_distance_m"],
                    "success": int(episode["success"]),
                })
        elif training_path.is_file():
            record = _read_record(training_path, experiment)
            training = record.get("training", record)
            runs[name] = {"training": training}
            row.update(_training_metrics(training), status="обучен, оценка ожидается")
        rows[name] = row

    baseline = rows.get("baseline") if "baseline" in runs else None
    lines = [
        "# Практика 2. Сравнение экспериментов",
        "",
        "| Запуск | Статус | Изменение | Команда запуска | mean_reward | SR | Δ mean_reward | Δ SR, п. п. | Обучение, с | Поведение |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, row in rows.items():
        successes = "—"
        if name in runs:
            if baseline:
                row["delta_reward"] = row["mean_reward"] - baseline["mean_reward"]
                row["delta_seconds"] = row["training_seconds"] - baseline["training_seconds"]
            if "successes" in row:
                successes = f"{row['successes']}/{row['episodes']}"
                if baseline and "successes" in baseline:
                    row["delta_success_rate_pp"] = row["success_rate_pct"] - baseline["success_rate_pct"]
        lines.append(
            f"| `{name}` | {row['status']} | {_cell(row['change'])} | `{_cell(row['command'])}` | "
            f"{_show(row, 'mean_reward')} | {successes} | {_show(row, 'delta_reward', signed=True)} | "
            f"{_show(row, 'delta_success_rate_pp', signed=True)} | {_show(row, 'training_seconds')} | "
            f"{_cell(row.get('behavior', '—'))} |"
        )

    lines.extend(["", "## Вывод по трём модификациям", "", _guided_conclusion(rows),
                  "", "## Изменения относительно baseline", ""])
    if baseline:
        lines.extend([
            "| Запуск | Δ mean reward | Δ успешности, п. п. | Δ времени обучения, с |",
            "|---|---:|---:|---:|",
        ])
        for name, row in rows.items():
            if name != "baseline":
                lines.append(
                    f"| `{name}` | {_show(row, 'delta_reward', signed=True)} | "
                    f"{_show(row, 'delta_success_rate_pp', signed=True)} | "
                    f"{_show(row, 'delta_seconds', signed=True)} |"
                )
    else:
        lines.append("Для расчёта разниц нужен результат baseline.")
    lines.extend([
        "",
        "При изменении весов награды меняется шкала mean reward. Для сравнения поведения "
        "используйте число успехов на десяти эпизодах и конечное расстояние до цели.",
    ])

    for experiment in experiments:
        name = experiment["name"]
        lines.extend([
            "", f"## `{name}`", "",
            experiment["change"], "", f"Гипотеза. {experiment['hypothesis']}", "",
            "```bash", experiment["command"], "```", "",
        ])
        if name in runs:
            result = runs[name]
            lines.extend([f"Чекпоинт: `{result['training']['checkpoint']}`.", ""])
            if "evaluation" in result:
                lines.append(result["evaluation"]["behavior"])
            else:
                lines.append("Обучение завершено. Ожидается оценка в десяти эпизодах.")
        else:
            lines.append("Результат запуска пока отсутствует.")
        if name == "box_target_weak":
            lines.append("")
            if baseline and "successes" in baseline and "successes" in rows[name]:
                row = rows[name]
                reward_verdict = "подтвердился" if row["delta_reward"] < 0 else "не подтвердился"
                success_verdict = "подтвердился" if row["successes"] < baseline["successes"] else "не подтвердился"
                lines.append(
                    f"Прогноз о снижении mean reward {reward_verdict} "
                    f"({_show(baseline, 'mean_reward')} → {_show(row, 'mean_reward')}). "
                    f"Прогноз о снижении числа успехов {success_verdict} "
                    f"({baseline['successes']}/10 → {row['successes']}/10)."
                )
                directions = int(row["delta_reward"] < 0) + int(row["successes"] < baseline["successes"])
                lines.extend(["", (
                    "Ни один показатель не снизился.",
                    "Один из двух показателей изменился в ожидаемом направлении.",
                    "Оба показателя изменились в ожидаемом направлении.",
                )[directions]])
                lines.append(
                    "Снижение веса box_target с 8 до 4 уменьшает вклад близости куба к цели "
                    "для одинаковой траектории и может изменить движение обученной политики. "
                    "Одна серия из 10 эпизодов даёт шаг успешности 10 п. п.; по этой серии "
                    "трудно судить, воспроизведётся ли эффект при другом seed обучения."
                )
            else:
                lines.append("Для проверки гипотезы нужны результаты baseline и box_target_weak.")

    output_dir.mkdir(parents=True, exist_ok=True)
    if write_curve_comparison(results_dir, output_dir):
        lines.extend(["", "## Кривая обучения", "",
                      "![Награда по итерациям](reward_curves.svg)", "",
                      "[Динамика и разброс финального участка](reward_curves.md)."])
    _write_csv(output_dir / "summary.csv", SUMMARY_COLUMNS, rows.values())
    _write_csv(output_dir / "episodes.csv", EPISODE_COLUMNS, episode_rows)
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
