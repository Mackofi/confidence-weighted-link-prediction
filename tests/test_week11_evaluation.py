import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch
from pykeen.triples import CoreTriplesFactory
from scipy.special import expit

from research.week04_07_validation_diagnostics import (
    capture_filtered_ranks, edge_strata, query_ndcg, subgroup_metrics,
)
from research.week11_final_evaluation import (
    calibrated_metrics, confidence_strata, disjoint, fit_calibration, load_split,
)
from src.metrics import graded_ndcg
from src.model import DistMultWithBias
from src.processed import ProcessedSplit, TrainingData


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_test_ndcg_masks_train_and_full_validation_but_keeps_all_test_targets(self):
        model = Mock()
        model.score_t.return_value = torch.tensor([[10.0, 9.0, 8.0, 7.0, 6.0]])
        known = torch.tensor([[0, 0, 0], [0, 0, 1]])
        test = torch.tensor([[0, 0, 2], [0, 0, 3]])
        data = TrainingData(
            train=ProcessedSplit(known, None),
            validation=ProcessedSplit(test, torch.tensor([0.3, 0.9], dtype=torch.float64)),
            dataset="cn15k", num_entities=5, num_relations=1, manifest_sha256="fixture",
        )
        values = query_ndcg(model, data)
        expected = (0.3 + 0.9 / math.log2(3)) / (0.9 + 0.3 / math.log2(3))
        self.assertAlmostEqual(values[(0, 0)][0], expected)
        self.assertTrue(values[(0, 0)][1])

    def test_tie_crossing_top_ten_uses_expected_discount(self):
        scores = torch.tensor([3.0] * 9 + [2.0] * 3)
        actual = graded_ndcg(scores, [9, 10], [1.0, 0.5], cutoff=10)
        discount = 1 / math.log2(11)
        ideal = 1 + 0.5 / math.log2(3)
        self.assertAlmostEqual(actual, (1.5 / 3 * discount) / ideal)

    def test_realistic_test_ranks_use_all_test_positives_for_every_subgroup(self):
        known = torch.tensor([[1, 0, 0], [2, 0, 2], [3, 0, 3]])
        test = torch.tensor([[0, 0, 1], [0, 0, 2]])
        data = TrainingData(
            train=ProcessedSplit(known, None), validation=ProcessedSplit(test, None),
            dataset="cn15k", num_entities=4, num_relations=1, manifest_sha256="fixture",
        )
        factory = CoreTriplesFactory(
            mapped_triples=known, num_entities=4, num_relations=1, create_inverse_triples=False
        )
        model = DistMultWithBias(factory, embedding_dim=1, seed=42)
        with torch.no_grad():
            next(model.entity_representations[0].parameters())[:, 0] = torch.tensor([1., 3., 2., 4.])
            next(model.relation_representations[0].parameters()).fill_(1)
            model.bias.zero_()
        _, ranks = capture_filtered_ranks(model, data)
        self.assertEqual(ranks["tail"][(0, 0, 2)], 2.0)
        strata = edge_strata(known, test)
        self.assertEqual(strata["other_non_self_loop"], [(0, 0, 2)])
        self.assertEqual(subgroup_metrics(strata["other_non_self_loop"], ranks)["tail"]["mrr"], 0.5)

    def test_realistic_test_ties_and_confidence_threshold(self):
        known = torch.tensor([[0, 0, 0]])
        test = torch.tensor([[0, 0, 1], [0, 0, 2]])
        split = ProcessedSplit(test, torch.tensor([0.85, 0.86], dtype=torch.float64))
        data = TrainingData(
            train=ProcessedSplit(known, None), validation=split,
            dataset="cn15k", num_entities=4, num_relations=1, manifest_sha256="fixture",
        )
        factory = CoreTriplesFactory(
            mapped_triples=known, num_entities=4, num_relations=1, create_inverse_triples=False
        )
        model = DistMultWithBias(factory, embedding_dim=1, seed=42)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        _, ranks = capture_filtered_ranks(model, data)
        self.assertEqual(ranks["tail"][(0, 0, 1)], 1.5)
        self.assertEqual(ranks["tail"][(0, 0, 2)], 1.5)
        high, low = confidence_strata(split)
        self.assertEqual(high, [(0, 0, 2)])
        self.assertEqual(low, [(0, 0, 1)])

    def test_calibration_fit_is_positive_and_does_not_use_test_labels(self):
        scores = np.linspace(-2, 2, 40)
        labels = expit(0.7 * scores + 0.4)
        fit = fit_calibration(scores, labels)
        self.assertGreater(fit["raw_slope"], 0)
        self.assertAlmostEqual(fit["raw_slope"], 0.7, places=5)
        self.assertAlmostEqual(fit["raw_intercept"], 0.4, places=5)
        self.assertLess(fit["calibration_mse"], 1e-12)
        original = dict(fit)
        result = calibrated_metrics(fit, scores, labels)
        self.assertLess(result["mse"], 1e-12)
        calibrated_metrics(fit, scores, np.ones_like(labels))
        self.assertEqual(fit, original)

    def test_antitonic_calibration_reports_constrained_near_constant_solution(self):
        scores = np.linspace(-2, 2, 40)
        fit = fit_calibration(scores, expit(-scores))
        self.assertGreater(fit["standardized_slope"], 0)
        self.assertTrue(fit["at_bound"])

    def test_invalid_calibration_and_split_overlap_fail(self):
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            fit_calibration(np.ones(4), np.full(4, 0.5))
        with self.assertRaisesRegex(ValueError, "finite"):
            fit_calibration(np.array([1.0, np.nan]), np.array([0.2, 0.3]))
        split = ProcessedSplit(torch.tensor([[0, 0, 1]]), None)
        with self.assertRaisesRegex(ValueError, "overlap"):
            disjoint(split, split)

    def test_final_split_loader_checks_hash_and_confidence(self):
        data = TrainingData(
            train=ProcessedSplit(torch.tensor([[0, 0, 1]]), None),
            validation=ProcessedSplit(torch.tensor([[1, 0, 0]]), None),
            dataset="cn15k", num_entities=3, num_relations=1, manifest_sha256="fixture",
        )
        content = b"head\trelation\ttail\tconfidence\n0\t0\t2\t0.85\n"
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = directory / "test.tsv"
            path.write_bytes(content)
            manifest = {
                "processed_sha256": {"test.tsv": hashlib.sha256(content).hexdigest()},
                "prepared_triples": {"test": 1}, "has_confidence": True,
            }
            (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            loaded = load_split(directory, "test", data)
            self.assertEqual(loaded.triples.tolist(), [[0, 0, 2]])
            self.assertEqual(loaded.confidence.tolist(), [0.85])
            path.write_bytes(content + b"\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_split(directory, "test", data)


if __name__ == "__main__":
    unittest.main()
