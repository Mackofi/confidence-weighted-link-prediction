import io
import unittest
from unittest.mock import patch

from research.week04_benchmark_audit import DATASETS, audit_dataset, audit_splits, parse_split


class BenchmarkAuditTests(unittest.TestCase):
    def test_duplicates_overlap_coverage_and_queries(self):
        train = parse_split(
            b"a\tr\tb\t0.2\na\tr\tb\t0.8\nb\ts\tc\t0.7\nx\tz\tx\t1.0\n",
            True,
            "train",
        )
        validation = parse_split(
            b"a\tr\tb\t0.9\nb\tr\ta\t0.6\na\tr\tc\t0.3\n"
            b"a\tr\tc\t0.3\nu\tr\ta\t0.7\n",
            True,
            "validation",
        )
        test = parse_split(
            b"a\tr\tb\t0.2\nb\tr\ta\t0.1\na\tr\td\t0.9\n"
            b"a\tr\tc\t0.6\nb\ts\ta\t0.8\na\tr\tx\t0.85\n",
            True,
            "test",
        )

        report = audit_splits({"train": train, "validation": validation, "test": test})
        self.assertEqual(report["splits"]["train"]["duplicate_rows"], 1)
        self.assertEqual(report["splits"]["train"]["triples_with_conflicting_confidences"], 1)
        self.assertEqual(report["overlaps"]["train_validation"]["unique_triples"], 1)
        self.assertEqual(report["overlaps"]["train_validation"]["different_confidence_sets"], 1)
        self.assertEqual(report["overlaps"]["validation_test"]["unique_triples"], 3)
        self.assertEqual(report["train_priority"]["validation"]["unique_triples"], 3)
        self.assertEqual(report["train_priority"]["test"]["unique_triples"], 3)
        self.assertEqual(
            report["train_priority"]["validation"]["novel_triples_with_same_relation_reverse_in_train"],
            1,
        )
        self.assertEqual(report["train_priority"]["test"]["clean_triples_with_unseen_train_entity"], 1)
        self.assertEqual(report["train_priority"]["test"]["tail_queries_with_multiple_targets"], 1)
        self.assertEqual(report["train_priority"]["test"]["targets_in_multi_target_queries"], 2)
        self.assertEqual(report["train_priority"]["test"]["tail_queries_with_distinct_confidences"], 1)

    def test_unweighted_triples_do_not_create_confidence_labels(self):
        split = parse_split(b"a\tr\tb\n", False, "binary")
        report = audit_splits({"train": split, "validation": split, "test": split})
        self.assertIsNone(report["splits"]["train"]["confidence_min"])
        self.assertIsNone(report["splits"]["train"]["confidence_max"])
        self.assertIsNone(report["train_priority"]["test"]["tail_queries_with_distinct_confidences"])

    def test_invalid_confidences_and_columns_are_rejected(self):
        for raw in (b"a\tr\tb\tnan\n", b"a\tr\tb\t1.1\n", b"a\tr\tb\tinvalid\n", b"a\tr\tb\n"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_split(raw, True, "bad")

    def test_hash_mismatch_is_rejected(self):
        fixture = {
            "revision": "example",
            "base_url": "https://example.invalid/",
            "has_confidence": False,
            "files": {"train": ("train.tsv", "0" * 64)},
        }
        with patch.dict(DATASETS, {"fixture": fixture}), patch(
            "research.week04_benchmark_audit.urllib.request.urlopen",
            return_value=io.BytesIO(b"a\tr\tb\n"),
        ):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                audit_dataset("fixture")


if __name__ == "__main__":
    unittest.main()
