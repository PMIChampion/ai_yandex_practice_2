"""Проверки протокола измерений без запуска многодневного эксперимента на CPU."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import training


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name)
        self.ppo = self.run_dir / "ppo"
        self.ppo.mkdir()
        self.checkpoint = self.ppo / "model_10.pt"
        self.checkpoint.write_bytes(b"fixture")
        (self.ppo / "duration.json").write_text('{"seconds": 2.5}')
        self.events = Mock()
        self.events.Tags.return_value = {"scalars": ["Train/mean_reward/time", "Train/mean_reward"]}
        self.events.Scalars.return_value = [
            SimpleNamespace(step=9, value=6.125), SimpleNamespace(step=10, value=2.375)
        ]

    def test_final_iteration_not_peak_and_complete_curve(self):
        result = training._training_result(self.run_dir, 11, self.events)
        self.assertEqual(result["mean_reward"], 2.375)
        self.assertEqual(result["seconds"], 2.5)
        self.assertEqual(self.run_dir / result["checkpoint"], self.checkpoint)
        self.events.Scalars.assert_called_once_with("Train/mean_reward")
        with (self.ppo / "reward_curve.csv").open(newline="") as stream:
            self.assertEqual(list(csv.reader(stream))[-2:], [["9", "6.125"], ["10", "2.375"]])

    def test_rejects_stale_checkpoint_and_stale_reward(self):
        self.checkpoint.rename(self.ppo / "model_9.pt")
        with self.assertRaises(RuntimeError):
            training._training_result(self.run_dir, 11, self.events)
        self.checkpoint.write_bytes(b"fixture")
        self.events.Scalars.return_value.pop()
        with self.assertRaises(RuntimeError):
            training._training_result(self.run_dir, 11, self.events)

    def test_worker_applies_single_reward_before_load_and_preserves_task(self):
        class Scales(dict):
            def to_dict(self):
                return dict(self)

        scales = Scales(box_target=8.0, robot_target_qpos=0.3)
        config = SimpleNamespace(episode_length=100, reward_config=SimpleNamespace(scales=scales))
        plan = dict(seed=1, num_envs=32, max_iters=11, reward={"box_target": 40.0})
        (self.ppo / "parameters.json").write_text(json.dumps(plan))
        course = Mock()
        course.ENV_NAME = "PandaPickCube"
        course.registry.get_default_config.return_value = config
        course.default_torch_device.return_value = "cpu"
        course.build_runner_cfg.return_value = {}

        def load_env(name, *, config):
            self.assertEqual(name, "PandaPickCube")
            self.assertEqual(dict(config.reward_config.scales), {"box_target": 40.0, "robot_target_qpos": 0.3})
            return SimpleNamespace(observation_size=42)

        course.registry.load.side_effect = load_env
        with patch.dict("sys.modules", {"train": course, "numpy": Mock()}), patch("sys.path", []):
            training._train_worker(self.run_dir, self.ppo)
        course.OnPolicyRunner.return_value.learn.assert_called_once_with(
            num_learning_iterations=11, init_at_random_ep_len=False
        )
        self.assertEqual(course.wrapper_torch.RSLRLBraxWrapper.call_args.kwargs["seed"], 1)
        self.assertEqual(course.wrapper_torch.RSLRLBraxWrapper.call_args.kwargs["num_actors"], 32)
        self.assertEqual(json.loads((self.ppo / "config.json").read_text())["seed"], 1)

    def test_one_factor_and_finite_values(self):
        for invalid in [{"gripper_box": 4, "box_target": 40}, {"typo": 1.0}, {"box_target": float("nan")}]:
            with self.subTest(reward=invalid), self.assertRaises(ValueError):
                training._validate(4096, 1001, 1, invalid)


if __name__ == "__main__":
    unittest.main()
