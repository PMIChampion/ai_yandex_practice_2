import csv
import json
import tempfile
import unittest
from pathlib import Path

from report import write_report


class ReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.results = Path(temp.name) / "results"
        self.output = Path(temp.name) / "report"
        self.experiments = [
            {"name": name, "change": change, "hypothesis": "Проверка.", "command": f"run {name}"}
            for name, change in (
                ("baseline", "Базовая конфигурация."),
                ("half_iterations", "Уменьшено число итераций."),
                ("box_target_strong", "Увеличен вес box_target."),
                ("qpos_strong", "Увеличен вес qpos."),
                ("box_target_weak", "Вес box_target изменён с 8 до 4."),
            )
        ]

    def save_result(self, name, reward, successes, seconds):
        path = self.results / name
        path.mkdir(parents=True)
        data = {
            "experiment": name, "settings": {},
            "training": {"mean_reward": reward, "seconds": seconds, "checkpoint": "weights.pt"},
            "evaluation": {
                "behavior": "Записанное наблюдение.",
                "episodes": [
                    {"seed": i, "success": i < successes,
                     "final_distance_m": 0.01 if i < successes else 0.05}
                    for i in range(10)
                ],
            },
        }
        (path / "result.json").write_text(json.dumps(data), encoding="utf-8")

    def csv_rows(self, filename):
        with (self.output / filename).open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def test_summary_preserves_change_and_launch_command(self):
        self.save_result("baseline", 7, 0, 3)
        write_report(self.results, self.output, self.experiments)
        rows = self.csv_rows("summary.csv")
        for experiment, row in zip(self.experiments, rows, strict=True):
            self.assertEqual(row["command"], experiment["command"])
            self.assertEqual(row["change"], experiment["change"])
        self.assertEqual(rows[0]["behavior"], "Записанное наблюдение.")
        self.assertEqual(rows[1]["behavior"], "")
        self.assertIn("Записанное наблюдение.", next(line for line in
                      (self.output / "report.md").read_text().splitlines() if line.startswith("| `baseline`")))

    def guided_conclusion(self):
        write_report(self.results, self.output, self.experiments)
        text = (self.output / "report.md").read_text(encoding="utf-8")
        return text.split("## Вывод по трём модификациям\n", 1)[1].split("\n##", 1)[0]

    def test_guided_comparison_ranks_magnitudes_preserves_direction_and_ties(self):
        self.save_result("baseline", 20, 5, 6)
        self.save_result("half_iterations", 10, 0, 3)
        self.save_result("box_target_strong", 30, 10, 6)
        self.save_result("qpos_strong", 20, 4, 6)
        self.save_result("box_target_weak", 90, 0, 6)
        text = self.guided_conclusion()
        self.assertIn("`half_iterations` (-50 п. п.), `box_target_strong` (+50 п. п.)", text)
        self.assertIn("`half_iterations` (-10), `box_target_strong` (+10)", text)
        self.assertNotIn("box_target_weak", text)
        self.assertIn("0/10", text)

    def test_equal_metrics_and_missing_runs(self):
        self.save_result("baseline", 5, 0, 3)
        self.save_result("half_iterations", 5, 0, 2)
        text = self.guided_conclusion()
        self.assertIn("нужны обучение и оценка", text)
        self.assertIn("box_target_strong", text)
        self.assertNotIn("Наибольшее", text)
        self.save_result("box_target_strong", 5, 0, 3)
        self.save_result("qpos_strong", 5, 0, 3)
        text = self.guided_conclusion()
        self.assertIn("SR совпадает с baseline", text)
        self.assertIn("mean_reward совпадает с baseline", text)
        self.assertNotIn("Наибольшее", text)

    def test_missing_baseline_preserves_measured_zero(self):
        self.save_result("box_target_weak", 5, 0, 0.1)
        write_report(self.results, self.output, self.experiments)
        rows = self.csv_rows("summary.csv")
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["status"], "нет результата")
        self.assertEqual(rows[0]["mean_reward"], "")
        self.assertEqual(rows[-1]["successes"], "0")
        self.assertEqual(rows[-1]["delta_seconds"], "")
        text = (self.output / "report.md").read_text(encoding="utf-8")
        self.assertIn("0/10", text)
        self.assertIn("Для расчёта разниц нужен результат baseline.", text)
        self.assertNotIn("Прогноз о снижении", text)

    def test_compares_each_hypothesis_component_and_exports_episodes(self):
        self.save_result("baseline", 12, 4, 9.0)
        self.save_result("box_target_weak", 5, 4, 7.5)
        write_report(self.results, self.output, self.experiments)
        row = self.csv_rows("summary.csv")[-1]
        self.assertEqual(float(row["delta_reward"]), -7)
        self.assertEqual(float(row["delta_success_rate_pp"]), 0)
        self.assertEqual(float(row["delta_seconds"]), -1.5)
        episodes = self.csv_rows("episodes.csv")
        self.assertEqual(len(episodes), 20)
        self.assertEqual(sum(int(e["success"]) for e in episodes), 8)
        text = (self.output / "report.md").read_text(encoding="utf-8")
        self.assertIn("о снижении mean reward подтвердился", text)
        self.assertIn("о снижении числа успехов не подтвердился", text)
        self.assertIn("Записанное наблюдение.", text)

    def test_rejects_incomplete_evaluation(self):
        self.save_result("baseline", 3, 0, 2)
        path = self.results / "baseline" / "result.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        result["evaluation"]["episodes"].pop()
        path.write_text(json.dumps(result), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "десяти разных seed"):
            write_report(self.results, self.output, self.experiments)

    def test_distance_at_threshold_is_failure(self):
        self.save_result("baseline", 3, 0, 2)
        path = self.results / "baseline" / "result.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        result["evaluation"]["episodes"][0]["success"] = True
        path.write_text(json.dumps(result), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "строго меньше 0.05"):
            write_report(self.results, self.output, self.experiments)

    def test_rejects_different_evaluation_seeds(self):
        self.save_result("baseline", 3, 0, 2)
        self.save_result("half_iterations", 3, 0, 2)
        path = self.results / "half_iterations" / "result.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        result["evaluation"]["episodes"][0]["seed"] = 42
        path.write_text(json.dumps(result), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "одинаковый набор seed"):
            write_report(self.results, self.output, self.experiments)

    def test_rejects_different_settings(self):
        self.save_result("baseline", 3, 0, 2)
        self.experiments[0]["settings"] = {"max_iters": 4}
        with self.assertRaisesRegex(ValueError, "настройки эксперимента"):
            write_report(self.results, self.output, self.experiments)

    def test_trained_but_not_evaluated(self):
        path = self.results / "baseline"
        path.mkdir(parents=True)
        training = {"mean_reward": 2, "seconds": 0, "checkpoint": "weights.pt"}
        (path / "training.json").write_text(json.dumps(training), encoding="utf-8")
        self.save_result("box_target_weak", 5, 0, 4)
        write_report(self.results, self.output, self.experiments)
        rows = self.csv_rows("summary.csv")
        self.assertEqual(rows[0]["status"], "обучен, оценка ожидается")
        self.assertEqual(rows[0]["training_seconds"], "0")
        self.assertEqual(rows[0]["mean_reward"], "2")
        self.assertEqual(rows[0]["successes"], "")
        self.assertEqual(rows[-1]["delta_success_rate_pp"], "")
        self.assertEqual(float(rows[-1]["delta_reward"]), 3)
        self.assertEqual(len(self.csv_rows("episodes.csv")), 10)
        text = (self.output / "report.md").read_text(encoding="utf-8")
        self.assertNotIn("Прогноз о снижении", text)


if __name__ == "__main__":
    unittest.main()
