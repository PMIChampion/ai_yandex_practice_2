import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import practice


class PracticeWorkflowTests(unittest.TestCase):
    def test_only_one_experimental_factor_changes(self):
        rows = practice.experiments()
        self.assertEqual(len({r["name"] for r in rows}), 5)
        baseline = rows[0]["settings"]
        for row in rows[1:]:
            changes = [k for k in baseline if baseline[k] != row["settings"][k]]
            self.assertEqual(len(changes), 1)
        self.assertEqual(rows[1]["settings"]["max_iters"], 500)
        self.assertEqual(rows[-1]["settings"]["reward"], {"box_target": 4.0})

    def test_completed_training_reused_after_evaluation_failure(self):
        item = practice.experiments()[0]

        def fake_train(upstream, attempt, **kwargs):
            ppo = attempt / "ppo"
            ppo.mkdir()
            for name in ("model_1000.pt", "config.json", "environment.json", "parameters.json", "reward_curve.csv"):
                (ppo / name).write_bytes(b"fixture")
            return dict(mean_reward=7.0, seconds=17.0, checkpoint="ppo/model_1000.pt")

        episodes = [dict(seed=n, final_distance_m=0.05, success=False) for n in range(42, 52)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "baseline"
            with patch("training.run_training", side_effect=fake_train) as train, patch(
                "evaluation.run_evaluation", side_effect=[RuntimeError("evaluation interrupted"),
                    {"episodes": episodes, "behavior": "test fixture"}]
            ) as evaluate:
                with self.assertRaises(RuntimeError):
                    practice.run_experiment(item, root, out)
                self.assertTrue((out / "training.json").is_file())
                self.assertFalse((out / "result.json").exists())
                practice.run_experiment(item, root, out)
                practice.run_experiment(item, root, out)
                self.assertEqual(train.call_count, 1)
                self.assertEqual(evaluate.call_count, 2)
                self.assertTrue((out / "reward_curve.csv").is_file())
                self.assertEqual(len(json.loads((out / "result.json").read_text())["evaluation"]["episodes"]), 10)


if __name__ == "__main__":
    unittest.main()
