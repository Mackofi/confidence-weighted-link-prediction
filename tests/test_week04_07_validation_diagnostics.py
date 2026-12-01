import unittest

import torch
from pykeen.triples import CoreTriplesFactory

from research.week04_07_validation_diagnostics import (
    capture_filtered_ranks,
    edge_strata,
    paired_query_bootstrap,
    query_ndcg,
)
from src.metrics import confidence_ranking
from src.model import DistMultWithBias
from src.processed import ProcessedSplit, TrainingData


class ReviewDiagnosticTests(unittest.TestCase):
    def test_paired_bootstrap_resamples_paired_query_differences(self):
        uniform = {(0, 0): (0.0, True), (1, 0): (0.75, True), (2, 0): (0.2, False)}
        weighted = {(0, 0): (0.25, True), (1, 0): (1.0, True), (2, 0): (0.9, False)}
        result = paired_query_bootstrap(uniform, weighted, resamples=100, seed=7)
        self.assertEqual(result["queries"], 2)
        self.assertEqual(result["mean_d1_minus_d0"], 0.25)
        self.assertEqual(result["percentile_95_interval"], [0.25, 0.25])
        self.assertEqual((result["positive"], result["negative"], result["unchanged"]), (2, 0, 0))
        with self.assertRaisesRegex(ValueError, "Paired query"):
            paired_query_bootstrap(uniform, {(0, 0): (0.25, True)})

    def test_subgroups_keep_the_full_validation_filter(self):
        train = torch.tensor([[1, 0, 0], [2, 0, 2], [3, 0, 3]])
        validation = torch.tensor([[0, 0, 1], [0, 0, 2]])
        confidence = torch.tensor([0.2, 0.8])
        data = TrainingData(
            train=ProcessedSplit(train, None),
            validation=ProcessedSplit(validation, confidence),
            dataset="cn15k",
            num_entities=4,
            num_relations=1,
            manifest_sha256="fixture",
        )
        factory = CoreTriplesFactory(
            mapped_triples=train, num_entities=4, num_relations=1, create_inverse_triples=False
        )
        model = DistMultWithBias(factory, embedding_dim=1, seed=42)
        with torch.no_grad():
            next(model.entity_representations[0].parameters())[:, 0] = torch.tensor([1.0, 3.0, 2.0, 4.0])
            next(model.relation_representations[0].parameters()).fill_(1.0)
            model.bias.zero_()
        groups = edge_strata(train, validation)
        self.assertEqual(groups["reverse_in_train"], [(0, 0, 1)])
        self.assertEqual(groups["other_non_self_loop"], [(0, 0, 2)])
        _, ranks = capture_filtered_ranks(model, data)
        self.assertEqual(ranks["tail"][(0, 0, 2)], 2.0)
        values = query_ndcg(model, data)
        aggregate = confidence_ranking(model, train, validation, confidence)
        self.assertEqual(values[(0, 0)][0], aggregate["distinct_confidence_ndcg_at_10"])


if __name__ == "__main__":
    unittest.main()
