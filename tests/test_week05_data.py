import csv
import io
import tempfile
import unittest
from pathlib import Path

from research.week04_benchmark_audit import parse_split
from src.prepare_data import prepare_splits, validation_partition, write_prepared


class PrepareDataTests(unittest.TestCase):
    def test_duplicates_split_priority_and_unseen_entities(self):
        source = {
            "train": parse_split(
                b"a\tr\tb\t0.2\na\tr\tb\t0.8\nb\tr\tc\t0.6\n", True, "train"
            ),
            "validation": parse_split(
                b"a\tr\tb\t1.0\na\tr\tc\t0.3\na\tr\tc\t0.5\n"
                b"a\tr\ta\t0.7\nu\tr\tb\t0.9\n",
                True,
                "validation",
            ),
            "test": parse_split(
                b"a\tr\tb\t0.1\na\tr\tc\t1.0\nc\tr\ta\t0.4\nu\tr\ta\t0.8\n",
                True,
                "test",
            ),
        }
        prepared = prepare_splits(source)
        self.assertEqual(prepared.entities, ["a", "b", "c"])
        self.assertEqual(prepared.relations, ["r"])
        self.assertEqual(prepared.splits["train"], [(0, 0, 1, 0.5), (1, 0, 2, 0.6)])
        partition = validation_partition("a", "r")
        self.assertEqual(prepared.splits[partition], [(0, 0, 0, 0.7), (0, 0, 2, 0.4)])
        self.assertEqual(prepared.splits["test"], [(2, 0, 0, 0.4)])
        self.assertEqual(prepared.stats["removed_for_train_coverage"], {"validation": 1, "test": 1})

    def test_binary_data_does_not_invent_confidence(self):
        source = {
            "train": parse_split(b"a\tr\tb\nb\tr\tc\n", False, "train"),
            "validation": parse_split(b"a\tr\tc\n", False, "validation"),
            "test": parse_split(b"c\tr\ta\n", False, "test"),
        }
        prepared = prepare_splits(source)
        self.assertEqual(prepared.splits["validation_calibration"], [])
        self.assertIsNone(prepared.splits["validation_select"][0][3])
        self.assertFalse(prepared.has_confidence)

    def test_output_is_idempotent_preserves_alignment_and_refuses_overwrite(self):
        source = {
            "train": parse_split(b"b\tr\ta\t0.8\na\tr\tb\t0.2\n", True, "train"),
            "validation": parse_split(b"a\tr\ta\t0.4\n", True, "validation"),
            "test": parse_split(b"b\tr\tb\t0.9\n", True, "test"),
        }
        prepared = prepare_splits(source)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            first = write_prepared("cn15k", prepared, output)
            self.assertEqual(first, write_prepared("cn15k", prepared, output))
            rows = list(csv.DictReader(io.StringIO((output / "train.tsv").read_text()), delimiter="\t"))
            self.assertEqual(
                [(row["head"], row["tail"], float(row["confidence"])) for row in rows],
                [("0", "1", 0.2), ("1", "0", 0.8)],
            )
            (output / "train.tsv").write_text("different", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                write_prepared("cn15k", prepared, output)


if __name__ == "__main__":
    unittest.main()
