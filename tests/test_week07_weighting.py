import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch

from src.processed import ProcessedSplit, TrainingData
from src.train_distmult import (
    BaselineConfig,
    FilteredNegativeSampler,
    _read_training_sources,
    fit_baseline,
    main,
    normalize_training_confidence,
    positive_negative_loss,
)


def tiny_data() -> TrainingData:
    return TrainingData(
        train=ProcessedSplit(
            triples=torch.tensor([[2, 0, 1], [0, 0, 1], [1, 0, 0], [1, 0, 2]]),
            confidence=torch.tensor([0.2, 0.8, 0.4, 0.6], dtype=torch.float64),
        ),
        validation=ProcessedSplit(
            triples=torch.tensor([[0, 0, 0], [0, 0, 2]]),
            confidence=torch.tensor([0.9, 0.3], dtype=torch.float64),
        ),
        dataset="cn15k",
        num_entities=3,
        num_relations=1,
        manifest_sha256="fixture",
    )


def tiny_config(**changes) -> BaselineConfig:
    return BaselineConfig(
        embedding_dim=4,
        batch_size=2,
        negatives_per_positive=2,
        epochs=2,
        validation_interval=1,
        threads=1,
        **changes,
    )


class ConfidenceWeightingTests(unittest.TestCase):
    def test_existing_positional_config_keeps_uniform_behavior(self):
        config = BaselineConfig("distmult", "cpu", 4)
        config.validate()
        self.assertEqual(config.embedding_dim, 4)
        self.assertEqual(config.weighting, "uniform")

    def test_training_wide_normalization_and_invalid_confidences(self):
        confidence = torch.tensor([0.0, 0.2, 0.8], dtype=torch.float64)
        weights, mean = normalize_training_confidence(confidence, expected_count=3)
        self.assertAlmostEqual(mean, 1 / 3)
        torch.testing.assert_close(weights, torch.tensor([0.0, 0.6, 2.4]))
        self.assertAlmostEqual(weights.mean().item(), 1.0)

        invalid = (
            None,
            torch.tensor([]),
            torch.tensor([0.1, 0.2]),
            torch.tensor([[0.1], [0.2], [0.3]]),
            torch.tensor([0.0, 0.0, 0.0]),
            torch.tensor([0.1, float("nan"), 0.3]),
            torch.tensor([0.1, float("inf"), 0.3]),
            torch.tensor([-0.1, 0.2, 0.3]),
            torch.tensor([0.1, 1.1, 0.3]),
        )
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_training_confidence(value, expected_count=3)

    def test_loss_and_gradients_use_one_weight_per_positive(self):
        positives = torch.tensor([[-2.0], [1.0], [0.25]], dtype=torch.float64, requires_grad=True)
        negative_values = [-1.0, 0.0, 2.0, -0.5, 0.25, 1.5]
        negatives = torch.tensor(
            [[value] for value in negative_values], dtype=torch.float64, requires_grad=True
        )
        weights = torch.tensor([0.0, 0.5, 2.0], dtype=torch.float64)
        loss = positive_negative_loss(positives, negatives, weights)
        expected = (
            sum(w * math.log1p(math.exp(-z)) for w, z in zip(weights.tolist(), [-2.0, 1.0, 0.25]))
            / 3
            + sum(math.log1p(math.exp(z)) for z in negative_values) / 6
        )
        self.assertAlmostEqual(loss.item(), expected)
        loss.backward()
        expected_positive_grad = torch.tensor(
            [[-w / (1 + math.exp(z)) / 3] for w, z in zip(weights.tolist(), [-2.0, 1.0, 0.25])],
            dtype=torch.float64,
        )
        expected_negative_grad = torch.tensor(
            [[1 / (1 + math.exp(-z)) / 6] for z in negative_values],
            dtype=torch.float64,
        )
        torch.testing.assert_close(positives.grad, expected_positive_grad)
        torch.testing.assert_close(negatives.grad, expected_negative_grad)
        torch.testing.assert_close(
            positive_negative_loss(positives, negatives, None),
            positive_negative_loss(positives, negatives, torch.ones_like(weights)),
        )
        with self.assertRaisesRegex(ValueError, "weight"):
            positive_negative_loss(positives, negatives, weights.unsqueeze(1))

    def test_paired_training_preserves_weight_alignment_and_negative_draws(self):
        data = tiny_data()
        samples = []
        batch_weights = []
        original_sample = FilteredNegativeSampler.sample
        original_loss = positive_negative_loss

        def record_sample(sampler, positives, count, generator, max_rounds=100):
            negatives = original_sample(sampler, positives, count, generator, max_rounds)
            samples.append((positives.clone(), negatives.clone()))
            return negatives

        def record_loss(positives, negatives, weights):
            batch_weights.append(None if weights is None else weights.detach().cpu().clone())
            return original_loss(positives, negatives, weights)

        with patch.object(FilteredNegativeSampler, "sample", new=record_sample), patch(
            "src.train_distmult.positive_negative_loss", new=record_loss
        ):
            uniform_result, uniform_state = fit_baseline(data, tiny_config())
            uniform_samples = samples[:]
            self.assertTrue(all(weight is None for weight in batch_weights))
            samples.clear()
            batch_weights.clear()
            weighted_result, weighted_state = fit_baseline(
                data, tiny_config(weighting="confidence")
            )

        self.assertEqual(len(samples), len(uniform_samples))
        confidence = data.train.confidence
        assert confidence is not None
        confidence_by_triple = dict(
            zip(map(tuple, data.train.triples.tolist()), confidence.tolist(), strict=True)
        )
        for (uniform_positives, uniform_negatives), (positives, negatives), weights in zip(
            uniform_samples, samples, batch_weights, strict=True
        ):
            torch.testing.assert_close(positives, uniform_positives, rtol=0, atol=0)
            torch.testing.assert_close(negatives, uniform_negatives, rtol=0, atol=0)
            expected = torch.tensor([confidence_by_triple[tuple(row)] / 0.5 for row in positives.tolist()])
            torch.testing.assert_close(weights, expected)
        self.assertEqual(uniform_result["history"][0], weighted_result["history"][0])
        self.assertEqual(weighted_result["config"]["weighting"], "confidence")
        self.assertAlmostEqual(weighted_result["positive_weighting"]["train_mean_confidence"], 0.5)
        self.assertTrue(any(not torch.equal(uniform_state[key], weighted_state[key]) for key in uniform_state))

    def test_identical_confidences_reproduce_uniform_training(self):
        data = tiny_data()
        assert data.train.confidence is not None
        data.train.confidence.fill_(0.4)
        uniform, uniform_state = fit_baseline(data, tiny_config())
        weighted, weighted_state = fit_baseline(data, tiny_config(weighting="confidence"))
        self.assertEqual(uniform["history"], weighted["history"])
        for key in uniform_state:
            torch.testing.assert_close(uniform_state[key], weighted_state[key], rtol=0, atol=0)

    def test_weighted_training_rejects_missing_or_binary_confidence(self):
        data = tiny_data()
        with self.assertRaisesRegex(ValueError, "Unknown positive weighting"):
            fit_baseline(data, tiny_config(weighting="invalid"))
        data.train.confidence = None
        with self.assertRaisesRegex(ValueError, "confidence"):
            fit_baseline(data, tiny_config(weighting="confidence"))
        data.dataset = "fb15k237"
        data.validation.confidence = None
        with self.assertRaisesRegex(ValueError, "CN15K"):
            fit_baseline(data, tiny_config(weighting="confidence"))

    def test_training_rejects_source_changes_during_the_run(self):
        sources = _read_training_sources()
        changed = {**sources, "model.py": sources["model.py"] + b"\n"}
        with patch("src.train_distmult._read_training_sources", side_effect=[sources, changed]):
            with self.assertRaisesRegex(RuntimeError, "changed during the run"):
                fit_baseline(tiny_data(), tiny_config())

    def test_cli_saves_verifiable_source_snapshot_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            args = ["train_distmult", "--epochs", "1", "--output-dir", str(output)]
            with patch("src.train_distmult.load_training_data", return_value=tiny_data()), patch(
                "sys.argv", args
            ):
                main()
                with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                    main()
            result = json.loads((output / "result.json").read_text(encoding="utf-8"))
            snapshot = output / "source_snapshot.zip"
            self.assertEqual(hashlib.sha256(snapshot.read_bytes()).hexdigest(), result["source_snapshot_sha256"])
            with ZipFile(snapshot) as archive:
                self.assertEqual(set(archive.namelist()), set(result["source_sha256"]))
                for name, digest in result["source_sha256"].items():
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), digest)

    def test_cli_rejects_source_changes_before_saving(self):
        sources = _read_training_sources()
        changed = {**sources, "model.py": sources["model.py"] + b"\n"}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            args = ["train_distmult", "--epochs", "1", "--output-dir", str(output)]
            with patch("src.train_distmult.load_training_data", return_value=tiny_data()), patch(
                "src.train_distmult._read_training_sources", side_effect=[sources, sources, changed]
            ), patch("sys.argv", args):
                with self.assertRaisesRegex(RuntimeError, "changed before saving"):
                    main()
            self.assertFalse(output.exists())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm is unavailable")
    def test_gpu_loss_and_gradients_match_cpu(self):
        cpu_positive = torch.tensor([[-2.0], [1.0], [0.25]], requires_grad=True)
        cpu_negative = torch.tensor([[-1.0], [0.0], [2.0]], requires_grad=True)
        weights = torch.tensor([0.0, 0.5, 2.0])
        gpu_positive = cpu_positive.detach().to("cuda").requires_grad_()
        gpu_negative = cpu_negative.detach().to("cuda").requires_grad_()
        cpu_loss = positive_negative_loss(cpu_positive, cpu_negative, weights)
        gpu_loss = positive_negative_loss(gpu_positive, gpu_negative, weights.to("cuda"))
        cpu_loss.backward()
        gpu_loss.backward()
        torch.testing.assert_close(cpu_loss, gpu_loss.cpu())
        torch.testing.assert_close(cpu_positive.grad, gpu_positive.grad.cpu())
        torch.testing.assert_close(cpu_negative.grad, gpu_negative.grad.cpu())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm is unavailable")
    def test_weighted_training_executes_on_gpu(self):
        result, state = fit_baseline(tiny_data(), tiny_config(weighting="confidence", device="cuda"))
        self.assertEqual(result["environment"]["device"], "cuda")
        self.assertGreater(result["peak_gpu_allocated_bytes"], 0)
        self.assertTrue(math.isfinite(result["best_validation_metric"]))
        self.assertTrue(all(value.device.type == "cpu" for value in state.values()))


if __name__ == "__main__":
    unittest.main()
