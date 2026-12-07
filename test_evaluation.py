import math
import unittest
from types import SimpleNamespace

from evaluation import EPISODES, SUCCESS_DISTANCE_M, _evaluate, _validate_seed


class EvaluationTests(unittest.TestCase):
    def test_terminal_distance_strictly_below_threshold_with_paired_seeds(self):
        # All trajectories start on target. End exactly at 5 cm, just below, or
        # above; only the second episode should pass, regardless of earlier states.
        first_seed = 41
        distances = [SUCCESS_DISTANCE_M, math.nextafter(SUCCESS_DISTANCE_M, 0.0)]
        distances.extend([0.20] * (EPISODES - 2))
        visited = []

        def rollout(env, policy, key, horizon, dictionary, reset, step):
            self.assertTrue(dictionary)
            self.assertEqual(horizon, 150)
            visited.append(key)
            end = distances[key - first_seed]
            return [0.0, end], 1.0, True, end < SUCCESS_DISTANCE_M, end

        env = SimpleNamespace(reset=object(), step=object(), observation_size={"state": 1})
        inference = SimpleNamespace(
            jax=SimpleNamespace(jit=lambda f: f, random=SimpleNamespace(PRNGKey=int)),
            rollout_single_episode=rollout, _pos_err=float, GRASP_Z_THRESHOLD=0.2,
        )
        result = _evaluate(inference, env, object(), 150, first_seed)
        self.assertEqual(visited, list(range(first_seed, first_seed + EPISODES)))
        self.assertEqual([row["seed"] for row in result["episodes"]], visited)
        self.assertEqual(result["successes"], 1)
        self.assertEqual(result["success_rate"], 0.1)
        self.assertFalse(result["episodes"][0]["success"])
        self.assertTrue(result["episodes"][1]["success"])
        self.assertEqual(result["episodes"][0]["steps"], 1)
        self.assertEqual(result["episodes"][0]["initial_distance_m"], 0.0)
        self.assertIn("1 из 10", result["behavior"])

    def test_seed_range_includes_last_uint32_key(self):
        _validate_seed(2**32 - EPISODES)
        for invalid in (-1, 2**32 - EPISODES + 1):
            with self.assertRaises(ValueError):
                _validate_seed(invalid)


if __name__ == "__main__":
    unittest.main()
