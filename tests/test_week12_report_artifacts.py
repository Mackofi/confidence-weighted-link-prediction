import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "week12_report_artifacts", ROOT / "research" / "week12_report_artifacts.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class HungarianFormattingTest(unittest.TestCase):
    def test_decimal_comma_and_signs(self):
        cases = [
            ((0.0845, 4, False), "0{,}0845"),
            ((0.010565, 4, True), "$+$0{,}0106"),
            ((-0.0016, 4, True), "$-$0{,}0016"),
            ((-0.00001, 4, True), "0{,}0000"),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                self.assertEqual(MODULE.hu(*args), expected)

    def test_rejects_non_finite_values(self):
        with self.assertRaises(ValueError):
            MODULE.hu(float("nan"), 4)

    def test_thousands_uses_thin_space(self):
        self.assertEqual(MODULE.thousands(193274), "193\\,274")
        self.assertEqual(MODULE.thousands(783), "783")


if __name__ == "__main__":
    unittest.main()
