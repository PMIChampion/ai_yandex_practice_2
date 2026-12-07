"""Сравнение журналов TensorBoard, экспортированных модулями обучения."""

import csv
import math
from pathlib import Path
from statistics import mean, pstdev


COLORS = {"baseline": "#145987", "half_iterations": "#ab4917"}
FIGURE = "reward_curves.svg"
NOTES = "reward_curves.md"


def _read_curve(path):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not {"iteration", "mean_reward"} <= set(reader.fieldnames or []):
            raise ValueError(f"{path}: нужны столбцы iteration и mean_reward")
        points = []
        for row in reader:
            step, reward = int(row["iteration"]), float(row["mean_reward"])
            if step < 0 or not math.isfinite(reward) or (points and step <= points[-1][0]):
                raise ValueError(f"{path}:{reader.line_num}: проверьте порядок итераций и значение награды")
            points.append((step, reward))
    return points


def _direction(change, threshold):
    if abs(change) <= threshold:
        return "малое изменение"
    return "рост" if change > 0 else "снижение"


def _observations(points):
    values = [reward for _, reward in points]
    lines = [
        f"Записано точек: {len(values)}. Первая итерация {points[0][0]} "
        f"(mean_reward {values[0]:.6g}), последняя {points[-1][0]} ({values[-1]:.6g})."
    ]
    if len(points) == 1:
        lines.append("Одной точки недостаточно для оценки динамики и разброса.")
        return lines
    width = max(1, len(points) // 5)
    span = max(values) - min(values)
    threshold = span * 0.05
    start = mean(values[:width])
    end = mean(values[-width:])
    delta = end - start
    lines.append(
        f"Средние первых и последних {width} точек: {start:.6g} и {end:.6g}. "
        f"Разница {delta:+.6g}, {_direction(delta, threshold)}."
    )
    if len(points) >= 3:
        tail = values[-2 * width:]
        previous = mean(tail[:width])
        delta = end - previous
        lines.append(
            f"Два последних неперекрывающихся окна по {width} точек: "
            f"{previous:.6g} и {end:.6g}. Разница {delta:+.6g}, {_direction(delta, threshold)}. "
            f"Стандартное отклонение на этих {len(tail)} точках {pstdev(tail):.6g}, "
            f"диапазон от {min(tail):.6g} до {max(tail):.6g}."
        )
    else:
        lines.append("Двух точек недостаточно, чтобы отдельно оценить динамику финального участка.")
    return lines


def _svg(series):
    left, top, width, height = 88, 59, 712, 278
    points = [p for curve in series.values() for p in curve]
    first, last = min(p[0] for p in points), max(p[0] for p in points)
    low, high = min(p[1] for p in points), max(p[1] for p in points)
    padding = (high - low) * 0.07 if high != low else max(1.0, abs(high) * 0.05)
    low, high = low - padding, high + padding

    def x(step):
        return left + width * ((step-first)/(last-first) if last != first else 0.5)

    def y(reward):
        return top + height * (high - reward) / (high - low)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 414" role="img" aria-labelledby="title description">',
        '<title id="title">Средняя награда PPO по итерациям</title>',
        '<desc id="description">Измерения mean_reward на общей шкале итераций и награды.</desc>',
        '<rect width="840" height="414" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#192c3a">',
        '<text x="88" y="29" font-size="20">Средняя награда PPO по итерациям</text>',
        '<text x="16" y="48">mean_reward</text>',
    ]
    for i in range(5):
        tick = low + (high - low) * i / 4
        ty = y(tick)
        parts.extend([
            f'<path d="M {left} {ty:.2f} h {width}" stroke="#d7dee2"/>',
            f'<text x="{left-8}" y="{ty+4:.2f}" text-anchor="end">{tick:.4g}</text>',
        ])
    parts.append(f'<path d="M {left} {top} v {height} h {width}" fill="none" stroke="#596b78"/>')
    ticks = sorted({first + round((last-first)*i/4) for i in range(5)})
    for tick in ticks:
        parts.append(f'<text x="{x(tick):.2f}" y="356" text-anchor="middle">{tick}</text>')
    parts.append('<text x="444" y="379" text-anchor="middle">Итерация обучения</text>')
    for i, (name, curve) in enumerate(series.items()):
        color = COLORS[name]
        dash = ' stroke-dasharray="7 4"' if name == "half_iterations" else ""
        coords = " ".join(f"{x(step):.2f},{y(reward):.2f}" for step, reward in curve)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"{dash}/>')
        if len(curve) == 1:
            parts.append(f'<circle cx="{x(curve[0][0]):.2f}" cy="{y(curve[0][1]):.2f}" r="3" fill="{color}"/>')
        lx = left + i * 165
        parts.append(f'<path d="M {lx} 399 h 26" stroke="{color}" stroke-width="2"{dash}/>')
        parts.append(f'<text x="{lx+33}" y="403">{name}</text>')
    parts.append("</g></svg>")
    return "\n".join(parts)


def write_curve_comparison(results_dir: Path, output_dir: Path) -> bool:
    """Записать график и сводку при наличии хотя бы одной измеренной точки."""
    series = {}
    for name in COLORS:
        path = results_dir / name / "reward_curve.csv"
        if path.is_file():
            points = _read_curve(path)
            if points:
                series[name] = points
    if not series:
        for filename in (NOTES, FIGURE):
            (output_dir / filename).unlink(missing_ok=True)
        return False
    lines = [
        "# Кривые обучения PPO", "",
        f"![Средняя награда по итерациям обучения]({FIGURE})", "",
        "Точки на графике получены из скаляров TensorBoard. Линии соединяют соседние "
        "измерения. Окно для описания содержит пятую часть записанных точек с округлением "
        "вниз, минимум одну. Изменение средних не более 5% полного диапазона данной "
        "кривой по модулю условно названо малым. Это описательное правило. Для проверки "
        "плато и колебаний откройте исходные кривые в TensorBoard: тренд тоже вносит вклад в разброс.",
    ]
    for name in COLORS:
        lines.extend(["", f"## `{name}`", ""])
        if name in series:
            lines.extend(_observations(series[name]))
        else:
            lines.append("Измерения пока отсутствуют.")
    if len(series) == 2:
        baseline = dict(series["baseline"])
        half = dict(series["half_iterations"])
        common = baseline.keys() & half.keys()
        lines.extend(["", "## Сравнение при одном бюджете итераций", ""])
        if common:
            step = max(common)
            delta = half[step] - baseline[step]
            lines.append(
                f"Последняя общая измеренная итерация {step}. Mean reward baseline "
                f"{baseline[step]:.6g}, half_iterations {half[step]:.6g}, разница "
                f"(half_iterations минус baseline) {delta:+.6g}."
            )
        else:
            lines.append("Серии не содержат измерений на одной и той же итерации.")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / FIGURE).write_text(_svg(series) + "\n", encoding="utf-8")
    (output_dir / NOTES).write_text("\n\n".join(part for part in lines if part) + "\n", encoding="utf-8")
    return True
