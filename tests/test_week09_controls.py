import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from pykeen.triples import CoreTriplesFactory

from research.week09_d3_collapse_diagnostic import (
    constant_regression_baseline,
    model_diagnostics,
)
from research.week09_validation_analysis import (
    distmult_source_unchanged,
    held_out_negative_overlap,
    matching_metadata,
    positive_confidence_errors,
    training_block_summary,
    validate_history,
    verify_stratified_permutation,
)
from src.model import DistMultWithBias, TransEWithBias
from src.processed import ProcessedSplit, TrainingData
from src.train_distmult import (
    BaselineConfig,
    FilteredNegativeSampler,
    confidence_regression_loss,
    create_baseline_model,
    fit_baseline,
    main,
    normalize_training_confidence,
    positive_negative_loss,
    relation_permutation,
    validate_training_confidence,
)


def tiny_data() -> TrainingData:
    return TrainingData(
        train=ProcessedSplit(
            triples=torch.tensor(
                [[0, 0, 0], [1, 0, 1], [2, 0, 2], [0, 0, 1], [1, 0, 2],
                 [2, 0, 3], [3, 0, 0], [0, 1, 0], [0, 1, 1], [1, 1, 2],
                 [3, 1, 4], [4, 1, 3]]
            ),
            confidence=torch.tensor(
                [0.2, 0.2, 0.8, 0.4, 0.3, 0.9, 0.5, 0.7, 0.1, 0.6, 0.8, 1.0],
                dtype=torch.float64,
            ),
        ),
        validation=ProcessedSplit(
            triples=torch.tensor([[0, 0, 2], [0, 0, 3], [4, 1, 2]]),
            confidence=torch.tensor([0.9, 0.3, 0.5], dtype=torch.float64),
        ),
        dataset="cn15k",
        num_entities=5,
        num_relations=2,
        manifest_sha256="fixture",
    )


def tiny_config(**changes) -> BaselineConfig:
    return BaselineConfig(
        embedding_dim=4,
        batch_size=3,
        negatives_per_positive=2,
        epochs=2,
        validation_interval=1,
        threads=1,
        **changes,
    )


def loop_groups(triples: torch.Tensor) -> torch.Tensor:
    return 2 * triples[:, 1] + (triples[:, 0] == triples[:, 2]).long()


class WeekNineControlsTests(unittest.TestCase):
    def test_regression_loss_and_gradients_match_formula(self):
        positive_values = [-2.0, 1.0, 0.25]
        negative_values = [-1.0, 0.0, 2.0, -0.5, 0.25, 1.5]
        targets = [0.0, 0.4, 1.0]
        positives = torch.tensor(positive_values, dtype=torch.float64).reshape(-1, 1).requires_grad_()
        negatives = torch.tensor(negative_values, dtype=torch.float64).reshape(-1, 1).requires_grad_()
        confidence = torch.tensor(targets, dtype=torch.float64)
        loss = confidence_regression_loss(positives, negatives, confidence)
        sigmoid = lambda x: 1.0 / (1.0 + math.exp(-x))
        p = [sigmoid(x) for x in positive_values]
        n = [sigmoid(x) for x in negative_values]
        expected = sum((x - c) ** 2 for x, c in zip(p, targets, strict=True)) / len(p)
        expected += sum(x**2 for x in n) / len(n)
        self.assertAlmostEqual(loss.item(), expected)
        loss.backward()
        positive_gradient = [[2 * (x - c) * x * (1 - x) / len(p)]
                             for x, c in zip(p, targets, strict=True)]
        negative_gradient = [[2 * x * x * (1 - x) / len(n)] for x in n]
        torch.testing.assert_close(positives.grad, torch.tensor(positive_gradient, dtype=torch.float64))
        torch.testing.assert_close(negatives.grad, torch.tensor(negative_gradient, dtype=torch.float64))

    def test_regression_validation_and_zero_targets(self):
        positives = torch.tensor([[0.0], [1.0]])
        negatives = torch.tensor([[0.0], [-1.0]])
        loss = confidence_regression_loss(positives, negatives, torch.zeros(2))
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(validate_training_confidence(torch.zeros(2), 2).mean().item(), 0)
        with self.assertRaisesRegex(ValueError, "positive"):
            normalize_training_confidence(torch.zeros(2), 2)
        for targets in (
            torch.tensor([]),
            torch.tensor([0.1]),
            torch.tensor([[0.1], [0.2]]),
            torch.tensor([float("nan"), 0.2]),
            torch.tensor([float("inf"), 0.2]),
            torch.tensor([-0.1, 0.2]),
            torch.tensor([0.1, 1.1]),
        ):
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                confidence_regression_loss(positives, negatives, targets)
        for p, n in (
            (torch.empty(0), negatives),
            (positives, torch.empty(0)),
            (torch.tensor([[float("inf")], [0.0]]), negatives),
            (positives, torch.tensor([[0.0], [float("nan")]])),
        ):
            with self.subTest(positives=p, negatives=n), self.assertRaises(ValueError):
                confidence_regression_loss(p, n, torch.zeros(2))
        for confidence in (None, torch.zeros(1), torch.tensor([0.0, float("nan")])):
            with self.subTest(confidence=confidence), self.assertRaises(ValueError):
                validate_training_confidence(confidence, 2)

        data = tiny_data()
        assert data.train.confidence is not None
        data.train.confidence.zero_()
        result, _ = fit_baseline(data, tiny_config(objective="confidence_regression"))
        self.assertEqual(result["confidence_regression"]["train_mean_confidence"], 0.0)
        data.train.confidence = None
        with self.assertRaisesRegex(ValueError, "confidence"):
            fit_baseline(data, tiny_config(objective="confidence_regression"))
        data.dataset, data.validation.confidence = "fb15k237", None
        with self.assertRaisesRegex(ValueError, "CN15K"):
            fit_baseline(data, tiny_config(objective="confidence_regression"))

    def test_invalid_or_incompatible_configuration_is_rejected(self):
        invalid = (
            {"objective": "invalid"},
            {"objective": "confidence_regression", "weighting": "confidence"},
            {"objective": "confidence_regression", "weighting": "relation_loop_permuted"},
            {"objective": "confidence_regression", "model": "transe"},
            {"weighting": "relation_loop_permuted", "permutation_seed": -1},
            {"weighting": "uniform", "permutation_seed": 1},
        )
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                tiny_config(**changes).validate()
        config = BaselineConfig("distmult", "cpu", 4)
        config.validate()
        self.assertEqual(config.objective, "classification")

    def test_stratified_permutation_preserves_blocks_and_random_state(self):
        data = tiny_data()
        groups = loop_groups(data.train.triples)
        confidence = data.train.confidence
        assert confidence is not None
        torch.manual_seed(17)
        before = torch.random.get_rng_state()
        indices = relation_permutation(groups, seed=300042)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(indices, relation_permutation(groups, seed=300042)))
        self.assertTrue(torch.equal(indices.sort().values, torch.arange(len(indices))))
        self.assertTrue(torch.equal(groups[indices], groups))
        self.assertEqual(indices[7].item(), 7)
        self.assertTrue(torch.any(indices != torch.arange(len(indices))))
        for group in groups.unique():
            mask = groups == group
            torch.testing.assert_close(
                confidence[indices][mask].sort().values, confidence[mask].sort().values, rtol=0, atol=0
            )

    def test_paired_training_keeps_samples_and_aligns_targets_and_weights(self):
        data = tiny_data()
        samples, batch_targets, states = [], [], []
        original_sample = FilteredNegativeSampler.sample
        original_classification = positive_negative_loss
        original_regression = confidence_regression_loss

        def record_model(*args, **kwargs):
            model = create_baseline_model(*args, **kwargs)
            states.append({key: value.detach().clone() for key, value in model.state_dict().items()})
            return model

        def record_sample(sampler, positives, count, generator, max_rounds=100):
            negatives = original_sample(sampler, positives, count, generator, max_rounds)
            samples.append((positives.clone(), negatives.clone()))
            return negatives

        def record_classification(positives, negatives, weights):
            batch_targets.append(None if weights is None else weights.detach().cpu().clone())
            return original_classification(positives, negatives, weights)

        def record_regression(positives, negatives, targets):
            batch_targets.append(targets.detach().cpu().clone())
            return original_regression(positives, negatives, targets)

        variants = {
            "d0": tiny_config(),
            "d1": tiny_config(weighting="confidence"),
            "d2s": tiny_config(weighting="relation_loop_permuted"),
            "d3": tiny_config(objective="confidence_regression"),
            "t0": tiny_config(model="transe"),
            "t1": tiny_config(model="transe", weighting="confidence"),
        }
        runs = {}
        with patch.object(FilteredNegativeSampler, "sample", new=record_sample), patch(
            "src.train_distmult.positive_negative_loss", new=record_classification
        ), patch("src.train_distmult.confidence_regression_loss", new=record_regression), patch(
            "src.train_distmult.create_baseline_model", new=record_model
        ):
            for name, config in variants.items():
                samples.clear()
                batch_targets.clear()
                result, _ = fit_baseline(data, config)
                runs[name] = (result, samples[:], batch_targets[:])

        for index in (1, 2, 3):
            for key, value in states[0].items():
                torch.testing.assert_close(states[index][key], value, rtol=0, atol=0)
        for key, value in states[4].items():
            torch.testing.assert_close(states[5][key], value, rtol=0, atol=0)
        self.assertEqual(runs["d0"][0]["history"][0], runs["d3"][0]["history"][0])
        self.assertEqual(runs["t0"][0]["history"][0], runs["t1"][0]["history"][0])

        confidence = data.train.confidence
        assert confidence is not None
        weights, _ = normalize_training_confidence(confidence, len(data.train.triples))
        indices = relation_permutation(loop_groups(data.train.triples), seed=300042)
        target_by_variant = {
            "d1": weights,
            "d2s": weights[indices],
            "d3": confidence.float(),
            "t1": weights,
        }
        triples = list(map(tuple, data.train.triples.tolist()))
        for name, (_, batches, targets) in runs.items():
            self.assertEqual(len(batches), len(runs["d0"][1]))
            for (positive, negative), (base_positive, base_negative) in zip(
                batches, runs["d0"][1], strict=True
            ):
                torch.testing.assert_close(positive, base_positive, rtol=0, atol=0)
                torch.testing.assert_close(negative, base_negative, rtol=0, atol=0)
            if name not in target_by_variant:
                self.assertTrue(all(target is None for target in targets))
                continue
            by_triple = dict(zip(triples, target_by_variant[name].tolist(), strict=True))
            for (positive, _), target in zip(batches, targets, strict=True):
                expected = torch.tensor([by_triple[tuple(row)] for row in positive.tolist()])
                torch.testing.assert_close(target, expected, rtol=0, atol=0)

    def test_cli_records_objective_and_stratified_permutation(self):
        data = tiny_data()
        mapping = relation_permutation(loop_groups(data.train.triples), seed=400042)
        digest = hashlib.sha256(",".join(map(str, mapping.tolist())).encode("ascii")).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            for name, options in (
                ("d3", ["--objective", "confidence_regression"]),
                ("d2s", ["--weighting", "relation_loop_permuted", "--permutation-seed", "400042"]),
            ):
                output = Path(directory) / name
                args = ["train_distmult", "--epochs", "1", "--output-dir", str(output), *options]
                with patch("src.train_distmult.load_training_data", return_value=data), patch("sys.argv", args):
                    main()
                result = json.loads((output / "result.json").read_text(encoding="utf-8"))
                if name == "d3":
                    self.assertEqual(result["config"]["objective"], "confidence_regression")
                    self.assertAlmostEqual(
                        result["confidence_regression"]["train_mean_confidence"],
                        data.train.confidence.mean().item(),
                    )
                else:
                    permutation = result["positive_weighting"]["permutation"]
                    self.assertEqual(permutation["grouping"], "relation_and_self_loop")
                    self.assertEqual(permutation["seed"], 400042)
                    self.assertEqual(permutation["source_indices_sha256"], digest)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm is unavailable")
    def test_gpu_regression_gradients_and_control_training(self):
        positive = torch.tensor([[-2.0], [1.0], [0.25]], requires_grad=True)
        negative = torch.tensor([[-1.0], [0.0], [2.0]], requires_grad=True)
        target = torch.tensor([0.0, 0.4, 1.0])
        gpu_positive = positive.detach().to("cuda").requires_grad_()
        gpu_negative = negative.detach().to("cuda").requires_grad_()
        cpu_loss = confidence_regression_loss(positive, negative, target)
        gpu_loss = confidence_regression_loss(gpu_positive, gpu_negative, target)
        cpu_loss.backward()
        gpu_loss.backward()
        torch.testing.assert_close(cpu_loss, gpu_loss.cpu())
        torch.testing.assert_close(positive.grad, gpu_positive.grad.cpu())
        torch.testing.assert_close(negative.grad, gpu_negative.grad.cpu())
        for changes in (
            {"objective": "confidence_regression"},
            {"weighting": "relation_loop_permuted"},
            {"model": "transe", "weighting": "confidence"},
        ):
            with self.subTest(changes=changes):
                result, state = fit_baseline(tiny_data(), tiny_config(device="cuda", **changes))
                self.assertEqual(result["environment"]["device"], "cuda")
                self.assertGreater(result["peak_gpu_allocated_bytes"], 0)
                self.assertTrue(math.isfinite(result["best_validation_metric"]))
                self.assertTrue(all(value.device.type == "cpu" for value in state.values()))


class TransECandidateScoringTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.factory = CoreTriplesFactory(
            mapped_triples=tiny_data().train.triples,
            num_entities=5,
            num_relations=2,
            create_inverse_triples=False,
        )
        self.model = TransEWithBias(self.factory, embedding_dim=7, seed=42)

    def test_optimized_shared_and_per_query_scores_and_gradients_match_original(self):
        for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model = self.model.to(dtype=dtype)
                representation = model.entity_representations[0]
                query = torch.randn(3, 7).to(dtype).requires_grad_()
                parameter = next(representation.parameters())
                for candidates in (None, torch.tensor([4, 1, 3]), torch.tensor([[4, 1], [0, 3], [2, 2]])):
                    embeddings = representation(indices=candidates)
                    expected = -torch.linalg.vector_norm(
                        query.unsqueeze(1) - (embeddings.unsqueeze(0) if candidates is None or candidates.ndim == 1
                                              else embeddings),
                        ord=1, dim=-1,
                    )
                    actual = model._candidate_scores(query, representation, candidates, 5, 2)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    actual_grads = torch.autograd.grad(actual.sum(), (query, parameter), retain_graph=True)
                    expected_grads = torch.autograd.grad(expected.sum(), (query, parameter))
                    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
                        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_self_loop_and_symmetric_score_identities(self):
        triples = torch.tensor([[0, 0, 0], [1, 0, 1], [2, 0, 2]])
        relation = self.model.relation_representations[0](indices=torch.tensor([0]))
        expected = self.model.bias - torch.linalg.vector_norm(relation, ord=1)
        torch.testing.assert_close(self.model.score_hrt(triples).reshape(-1), expected.expand(3), atol=1e-6, rtol=0)
        distmult = DistMultWithBias(self.factory, embedding_dim=7, seed=42)
        forward = torch.tensor([[0, 0, 1], [1, 1, 2]])
        reverse = forward[:, [2, 1, 0]]
        torch.testing.assert_close(distmult.score_hrt(forward), distmult.score_hrt(reverse))

    def test_mixed_entity_relation_dtypes_retain_original_scoring(self):
        model = self.model
        model.relation_representations[0].double()
        entity, relation = model.entity_representations[0], model.relation_representations[0]
        hr = torch.tensor([[0, 0], [1, 1]])
        ht = torch.tensor([[0, 1], [1, 2]])
        with patch("src.model.torch.cdist", side_effect=AssertionError("Mixed dtypes must use the original path")):
            tails = model.score_t(hr, slice_size=2)
            relations = model.score_r(ht, slice_size=1)
        expected_tails = -torch.linalg.vector_norm(
            (entity(indices=hr[:, 0]) + relation(indices=hr[:, 1])).unsqueeze(1)
            - entity(indices=None).unsqueeze(0),
            ord=1, dim=-1,
        ) + model.bias
        expected_relations = -torch.linalg.vector_norm(
            (entity(indices=ht[:, 1]) - entity(indices=ht[:, 0])).unsqueeze(1)
            - relation(indices=None).unsqueeze(0),
            ord=1, dim=-1,
        ) + model.bias
        torch.testing.assert_close(tails, expected_tails, rtol=0, atol=0)
        torch.testing.assert_close(relations, expected_relations, rtol=0, atol=0)
        self.assertEqual(tails.dtype, torch.float64)
        self.assertEqual(relations.dtype, torch.float64)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm is unavailable")
    def test_gpu_retains_original_scoring_path(self):
        model = self.model.to("cuda")
        query = torch.tensor([[0, 0], [1, 1]], device="cuda")
        with patch("src.model.torch.cdist", side_effect=AssertionError("GPU must not use cdist")):
            actual = model.score_t(query, slice_size=2)
        entity, relation = model.entity_representations[0], model.relation_representations[0]
        expected = -torch.linalg.vector_norm(
            (entity(indices=query[:, 0]) + relation(indices=query[:, 1])).unsqueeze(1)
            - entity(indices=None).unsqueeze(0),
            ord=1,
            dim=-1,
        ) + model.bias
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class WeekNineAnalysisTests(unittest.TestCase):
    def test_constant_d3_optimum_and_invalid_targets(self):
        baseline = constant_regression_baseline(torch.tensor([0.0, 1.0]))
        self.assertAlmostEqual(baseline["training_mean_confidence"], 0.5)
        self.assertAlmostEqual(baseline["constant_prediction"], 0.25)
        self.assertAlmostEqual(baseline["unregularized_constant_loss"], 0.375)
        for confidence in (torch.tensor([]), torch.tensor([float("nan")]), torch.tensor([1.1])):
            with self.subTest(confidence=confidence), self.assertRaises(ValueError):
                constant_regression_baseline(confidence)

    def test_model_diagnostics_identify_a_constant_distmult_model(self):
        data = tiny_data()
        factory = CoreTriplesFactory(
            mapped_triples=data.train.triples,
            num_entities=data.num_entities,
            num_relations=data.num_relations,
            create_inverse_triples=False,
        )
        model = DistMultWithBias(factory, embedding_dim=4, seed=42)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        result = model_diagnostics(model, data)
        self.assertEqual(result["all_triples_real_arithmetic_product_bound"], 0)
        self.assertEqual(result["selection_queries"], 2)
        self.assertEqual(result["selection_queries_all_candidates_exactly_tied"], 2)
        self.assertEqual(result["selection_candidate_score_span_max"], 0)
        self.assertEqual(result["training_positive_prediction_min"], 0.5)
        self.assertEqual(result["training_positive_prediction_max"], 0.5)

    def test_pre_fix_source_check_allows_only_transe_class_changes(self):
        original = b"class DistMultWithBias:\n    x = 1\nclass TransEWithBias:\n    x = 2\n"
        transe_changed = b"class DistMultWithBias:\n    x = 1\nclass TransEWithBias:\n    x = 3\n"
        distmult_changed = b"class DistMultWithBias:\n    x = 4\nclass TransEWithBias:\n    x = 3\n"
        self.assertTrue(distmult_source_unchanged(original, transe_changed))
        self.assertFalse(distmult_source_unchanged(original, distmult_changed))

    def test_training_block_summary_counts_singletons_and_constant_blocks(self):
        result = training_block_summary(tiny_data())
        self.assertEqual(result["nonempty_blocks"], 4)
        self.assertEqual(result["singleton_blocks"], 1)
        self.assertEqual(result["single_confidence_blocks"], 1)
        self.assertEqual(result["triples_in_single_confidence_blocks"], 1)

    def test_metadata_checks_allow_only_tiny_floating_reduction_differences(self):
        expected = {"mean": 0.6251687998202792, "mode": "confidence", "count": 10}
        self.assertTrue(matching_metadata({**expected, "mean": 0.6251687998202793}, expected))
        self.assertFalse(matching_metadata({**expected, "mean": 0.6251688}, expected))
        self.assertFalse(matching_metadata({**expected, "mode": "uniform"}, expected))
        self.assertFalse(matching_metadata({"mean": expected["mean"]}, expected))
        self.assertFalse(matching_metadata(None, expected))

    def test_confidence_error_uses_raw_sigmoid_and_training_mean(self):
        data = tiny_data()
        predictions = torch.tensor([0.2, 0.8, 0.4])
        model = Mock()
        model.score_hrt.return_value = torch.logit(predictions).reshape(-1, 1)
        result = positive_confidence_errors(model, data)
        actual = data.validation.confidence
        training = data.train.confidence
        assert actual is not None and training is not None
        expected = predictions.double() - actual
        constant = training.mean() - actual
        self.assertAlmostEqual(result["raw_sigmoid_mse"], expected.square().mean().item())
        self.assertAlmostEqual(result["raw_sigmoid_mae"], expected.abs().mean().item())
        self.assertAlmostEqual(result["training_mean_constant"], training.mean().item())
        self.assertAlmostEqual(result["constant_mse"], constant.square().mean().item())
        self.assertNotAlmostEqual(result["training_mean_constant"], actual.mean().item())

    def test_overlap_counts_occurrences_and_unique_selection_positives(self):
        data = tiny_data()

        def fake_sample(sampler, positives, count, generator, max_rounds=100):
            samples = torch.tensor([4, 0, 4]).repeat(len(positives), count, 1)
            samples[0, 0] = data.validation.triples[0]
            samples[1, 2] = data.validation.triples[0]
            samples[2, 0] = data.validation.triples[1]
            return samples

        with patch.object(FilteredNegativeSampler, "sample", new=fake_sample):
            result = held_out_negative_overlap(data, seed=42)
        self.assertEqual(result["sampled_negative_occurrences"], 60)
        self.assertEqual(result["matching_selection_positive_occurrences"], 3)
        self.assertEqual(result["distinct_matching_selection_triples"], 2)
        self.assertAlmostEqual(result["matching_occurrence_fraction"], 0.05)

    def test_history_selects_the_first_best_checkpoint(self):
        history = [{
            "epoch": 0,
            "selection_metric": 0.0,
            "validation": {"confidence_ranking": {"distinct_confidence_ndcg_at_10": 0.0}},
        }]
        metrics = {5: 0.2, 10: 0.3, 15: 0.3, 20: 0.1}
        for epoch in range(1, 21):
            row = {"epoch": epoch, "train_loss": 1.0}
            if epoch in metrics:
                row["selection_metric"] = metrics[epoch]
                row["validation"] = {
                    "confidence_ranking": {"distinct_confidence_ndcg_at_10": metrics[epoch]}
                }
            history.append(row)
        result = {"history": history, "best_epoch": 10, "best_validation_metric": 0.3}
        validate_history(result, "fixture")
        result["best_epoch"] = 15
        with self.assertRaisesRegex(ValueError, "first best"):
            validate_history(result, "fixture")

    def test_stratified_analysis_reconstructs_and_checks_metadata(self):
        data = tiny_data()
        confidence = data.train.confidence
        assert confidence is not None
        weights, mean = normalize_training_confidence(confidence, len(data.train.triples))
        indices = relation_permutation(loop_groups(data.train.triples), 300042)
        metadata = {
            "seed": 300042,
            "source_indices_sha256": hashlib.sha256(
                ",".join(map(str, indices.tolist())).encode("ascii")
            ).hexdigest(),
            "moved_indices": int((indices != torch.arange(len(indices))).sum()),
            "changed_confidences": int((confidence[indices] != confidence).sum()),
            "changed_weights": int((weights[indices] != weights).sum()),
            "grouping": "relation_and_self_loop",
        }
        result = {"positive_weighting": {"train_mean_confidence": mean, "permutation": metadata}}
        torch.testing.assert_close(verify_stratified_permutation(data, result, 300042), indices)
        metadata["changed_weights"] += 1
        with self.assertRaisesRegex(ValueError, "metadata"):
            verify_stratified_permutation(data, result, 300042)


if __name__ == "__main__":
    unittest.main()
