import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from curves import write_curve_comparison


class CurveComparisonTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.runs = Path(temp.name) / "runs"
        self.out = Path(temp.name) / "reports"

    def save(self, name, rows):
        folder = self.runs / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "reward_curve.csv"
        path.write_text("iteration,mean_reward\n" + "".join(f"{i},{r}\n" for i, r in rows), encoding="utf-8")
        return path

    def markdown(self):
        return (self.out / "reward_curves.md").read_text(encoding="utf-8")

    def test_partial_and_absent_results(self):
        self.assertFalse(write_curve_comparison(self.runs, self.out))
        self.assertFalse(self.out.exists())
        path = self.save("half_iterations", [(19, 0)])
        self.assertTrue(write_curve_comparison(self.runs, self.out))
        root = ElementTree.parse(self.out / "reward_curves.svg")
        self.assertEqual(len(root.findall(".//{*}circle")), 1)
        self.assertIn("Одной точки недостаточно", self.markdown())
        self.assertIn("Измерения пока отсутствуют", self.markdown())
        path.unlink()
        self.save("baseline", [])
        self.assertFalse(write_curve_comparison(self.runs, self.out))
        self.assertEqual(list(self.out.iterdir()), [])

    def test_numeric_comparison_and_final_flat_section(self):
        self.save("baseline", [(i, min(i, 6)) for i in range(10)])
        self.save("half_iterations", [(i, -i) for i in range(5)])
        self.assertTrue(write_curve_comparison(self.runs, self.out))
        root = ElementTree.parse(self.out / "reward_curves.svg")
        self.assertEqual(len(root.findall(".//{*}polyline")), 2)
        text = self.markdown()
        self.assertIn("малое изменение", text)
        self.assertIn("снижение", text)
        self.assertIn("рост", text)
        self.assertIn("Последняя общая измеренная итерация 4.", text)
        self.assertIn("(half_iterations минус baseline) -8.", text)

    def test_distinct_iterations_do_not_get_compared(self):
        self.save("baseline", [(2, 1), (4, 1)])
        self.save("half_iterations", [(1, 1), (3, 1)])
        self.assertTrue(write_curve_comparison(self.runs, self.out))
        self.assertIn("не содержат измерений на одной и той же итерации", self.markdown())

    def test_rejects_nonfinite_and_nonincreasing_input(self):
        for rows in ([(0, "nan")], [(2, 1), (2, 2)]):
            with self.subTest(rows=rows):
                self.save("baseline", rows)
                with self.assertRaises(ValueError):
                    write_curve_comparison(self.runs, self.out)


if __name__ == "__main__":
    unittest.main()
