import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from research.week08_validation_analysis import read_pilot, replay_comparison, training_structure
from src.processed import ProcessedSplit, TrainingData
from src.train_distmult import (
    BaselineConfig,
    FilteredNegativeSampler,
    create_baseline_model,
    fit_baseline,
    main,
    normalize_training_confidence,
    positive_negative_loss,
    relation_permutation,
)


def tiny_data() -> TrainingData:
    return TrainingData(
        train=ProcessedSplit(
            triples=torch.tensor(
                [[0, 0, 1], [1, 1, 2], [2, 0, 3], [3, 1, 4],
                 [4, 0, 0], [0, 1, 3], [1, 0, 4], [2, 1, 0]]
            ),
            confidence=torch.tensor([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=torch.float64),
        ),
        validation=ProcessedSplit(
            triples=torch.tensor([[0, 0, 2], [0, 0, 3], [4, 1, 1]]),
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


class RelationPermutationTests(unittest.TestCase):
    def test_permutation_is_reproducible_bijective_and_relation_local(self):
        relations = torch.tensor([7, 0, 7, 5, 0, 7, 0, 7, 0, 7, 0, 7])
        values = torch.tensor([0.2, 0.4, 0.2, 0.9, 0.5, 0.3, 0.6, 0.4, 0.7, 0.5, 0.8, 0.6])
        original_relations, original_values = relations.clone(), values.clone()
        torch.manual_seed(17)
        global_state = torch.random.get_rng_state()
        mapping = relation_permutation(relations, seed=300042)
        self.assertTrue(torch.equal(global_state, torch.random.get_rng_state()))
        torch.testing.assert_close(mapping, relation_permutation(relations, seed=300042), rtol=0, atol=0)
        torch.testing.assert_close(mapping.sort().values, torch.arange(len(relations)), rtol=0, atol=0)
        torch.testing.assert_close(relations[mapping], relations, rtol=0, atol=0)
        self.assertEqual(mapping[3].item(), 3)
        self.assertTrue(torch.any(mapping != torch.arange(len(relations))))
        for relation in torch.unique(relations):
            mask = relations == relation
            torch.testing.assert_close(values[mapping][mask].sort().values, values[mask].sort().values)
        torch.testing.assert_close(relations, original_relations, rtol=0, atol=0)
        torch.testing.assert_close(values, original_values, rtol=0, atol=0)

    def test_invalid_permutation_inputs_and_configuration_are_rejected(self):
        invalid = (
            (torch.tensor([], dtype=torch.long), 1),
            (torch.tensor([[0, 1]]), 1),
            (torch.tensor([0.0, 1.0]), 1),
            (torch.tensor([0, -1]), 1),
            (torch.tensor([0, 1]), -1),
            (torch.tensor([0, 1]), 2**64),
        )
        for relations, seed in invalid:
            with self.subTest(relations=relations, seed=seed), self.assertRaises(ValueError):
                relation_permutation(relations, seed=seed)
        for weighting, seed in (("uniform", 3), ("confidence", 3), ("relation_permuted", -1)):
            with self.subTest(weighting=weighting, seed=seed), self.assertRaises(ValueError):
                tiny_config(weighting=weighting, permutation_seed=seed).validate()

    def test_paired_training_preserves_batches_negatives_and_weight_alignment(self):
        data = tiny_data()
        sampled = []
        batch_weights = []
        initial_states = []
        original_sample = FilteredNegativeSampler.sample
        original_loss = positive_negative_loss

        def record_model(*args, **kwargs):
            model = create_baseline_model(*args, **kwargs)
            initial_states.append({key: value.detach().clone() for key, value in model.state_dict().items()})
            return model

        def record_sample(sampler, positives, count, generator, max_rounds=100):
            negatives = original_sample(sampler, positives, count, generator, max_rounds)
            sampled.append((positives.clone(), negatives.clone()))
            return negatives

        def record_loss(positives, negatives, weights):
            batch_weights.append(None if weights is None else weights.detach().cpu().clone())
            return original_loss(positives, negatives, weights)

        runs = {}
        variants = (
            ("uniform", tiny_config()),
            ("confidence", tiny_config(weighting="confidence")),
            ("permuted_default", tiny_config(weighting="relation_permuted")),
            ("permuted_alternative", tiny_config(weighting="relation_permuted", permutation_seed=400042)),
        )
        with patch.object(FilteredNegativeSampler, "sample", new=record_sample), patch(
            "src.train_distmult.positive_negative_loss", new=record_loss
        ), patch("src.train_distmult.create_baseline_model", new=record_model):
            for name, config in variants:
                sampled.clear()
                batch_weights.clear()
                result, _ = fit_baseline(data, config)
                runs[name] = (result, sampled[:], batch_weights[:])

        self.assertEqual(len(initial_states), len(variants))
        for state in initial_states[1:]:
            for key, expected in initial_states[0].items():
                torch.testing.assert_close(state[key], expected, rtol=0, atol=0)
        confidence = data.train.confidence
        assert confidence is not None
        original_weights, _ = normalize_training_confidence(confidence, len(data.train.triples))
        triples = list(map(tuple, data.train.triples.tolist()))
        for name, (result, batches, weights) in runs.items():
            self.assertEqual(result["history"][0], runs["uniform"][0]["history"][0])
            self.assertEqual(len(batches), len(runs["uniform"][1]))
            for (positives, negatives), (base_positive, base_negative) in zip(
                batches, runs["uniform"][1], strict=True
            ):
                torch.testing.assert_close(positives, base_positive, rtol=0, atol=0)
                torch.testing.assert_close(negatives, base_negative, rtol=0, atol=0)
            if name == "uniform":
                self.assertTrue(all(weight is None for weight in weights))
                continue
            if name == "confidence":
                assigned = original_weights
            else:
                seed = 300042 if name == "permuted_default" else 400042
                mapping = relation_permutation(data.train.triples[:, 1], seed=seed)
                assigned = original_weights[mapping]
            weight_by_triple = dict(zip(triples, assigned.tolist(), strict=True))
            for (positives, _), actual in zip(batches, weights, strict=True):
                expected = torch.tensor([weight_by_triple[tuple(row)] for row in positives.tolist()])
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_identical_confidences_reproduce_uniform_training(self):
        data = tiny_data()
        assert data.train.confidence is not None
        data.train.confidence.fill_(0.4)
        uniform, uniform_state = fit_baseline(data, tiny_config())
        permuted, permuted_state = fit_baseline(data, tiny_config(weighting="relation_permuted"))
        self.assertEqual(uniform["history"], permuted["history"])
        for key in uniform_state:
            torch.testing.assert_close(uniform_state[key], permuted_state[key], rtol=0, atol=0)

    def test_permuted_weighting_rejects_missing_or_binary_confidence(self):
        data = tiny_data()
        data.train.confidence = None
        with self.assertRaisesRegex(ValueError, "confidence"):
            fit_baseline(data, tiny_config(weighting="relation_permuted"))
        data.dataset = "fb15k237"
        data.validation.confidence = None
        with self.assertRaisesRegex(ValueError, "CN15K"):
            fit_baseline(data, tiny_config(weighting="relation_permuted"))

    def test_cli_records_effective_seed_and_permutation_fingerprint(self):
        data = tiny_data()
        mapping = relation_permutation(data.train.triples[:, 1], seed=400042)
        expected_digest = hashlib.sha256(
            ",".join(map(str, mapping.tolist())).encode("ascii")
        ).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            args = [
                "train_distmult", "--epochs", "1", "--weighting", "relation_permuted",
                "--permutation-seed", "400042", "--output-dir", str(output),
            ]
            with patch("src.train_distmult.load_training_data", return_value=data), patch("sys.argv", args):
                main()
            result = json.loads((output / "result.json").read_text(encoding="utf-8"))
            permutation = result["positive_weighting"]["permutation"]
            self.assertEqual(result["config"]["permutation_seed"], 400042)
            self.assertEqual(permutation["seed"], 400042)
            self.assertEqual(permutation["source_indices_sha256"], expected_digest)
            self.assertEqual(
                permutation["moved_indices"], int((mapping != torch.arange(len(mapping))).sum().item())
            )
            confidence = data.train.confidence
            assert confidence is not None
            self.assertEqual(
                permutation["changed_confidences"], int((confidence[mapping] != confidence).sum().item())
            )
            original_weights, _ = normalize_training_confidence(confidence, len(data.train.triples))
            self.assertEqual(
                permutation["changed_weights"], int((original_weights[mapping] != original_weights).sum().item())
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm is unavailable")
    def test_permuted_weighting_executes_on_gpu(self):
        result, state = fit_baseline(
            tiny_data(), tiny_config(weighting="relation_permuted", device="cuda")
        )
        self.assertEqual(result["environment"]["device"], "cuda")
        self.assertEqual(result["positive_weighting"]["permutation"]["seed"], 300042)
        self.assertGreater(result["peak_gpu_allocated_bytes"], 0)
        self.assertTrue(all(value.device.type == "cpu" for value in state.values()))


class PilotAnalysisTests(unittest.TestCase):
    def test_analysis_reconstructs_and_checks_permutation_and_source_archive(self):
        data = tiny_data()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            args = [
                "train_distmult", "--epochs", "20", "--weighting", "relation_permuted",
                "--permutation-seed", "400042", "--output-dir", str(output),
            ]
            with patch("src.train_distmult.load_training_data", return_value=data), patch("sys.argv", args):
                main()
            result, state = read_pilot(output, data, 42, "relation_permuted")
            self.assertTrue(state)
            self.assertEqual(result["positive_weighting"]["permutation"]["seed"], 400042)
            result_path = output / "result.json"
            result["positive_weighting"]["permutation"]["changed_weights"] += 1
            result_path.write_text(json.dumps(result), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "permutation metadata"):
                read_pilot(output, data, 42, "relation_permuted")
            with (output / "source_snapshot.zip").open("ab") as archive:
                archive.write(b"changed")
            with self.assertRaisesRegex(ValueError, "archive SHA-256 mismatch"):
                read_pilot(output, data, 42, "relation_permuted")

    def test_replay_comparison_detects_tensor_and_permutation_changes(self):
        config = {"seed": 42, "weighting": "relation_permuted", "permutation_seed": None}
        result = {
            "config": config,
            "positive_weighting": {"permutation": {"seed": 300042, "source_indices_sha256": "a"}},
            "history": [{"epoch": 1}],
            "best_epoch": 1,
            "filtered_validation_ranking": {"both": {"mrr": 0.1}},
        }
        state = {"embedding": torch.tensor([1.0, 2.0])}
        same = replay_comparison(result, state, result, state)
        self.assertTrue(same["identical_checkpoint_tensors"])
        changed = replay_comparison(result, state, result, {"embedding": torch.tensor([1.0, 3.0])})
        self.assertFalse(changed["identical_checkpoint_tensors"])
        self.assertEqual(changed["max_absolute_parameter_difference"], 1.0)
        altered = {
            **result,
            "positive_weighting": {"permutation": {"seed": 400042, "source_indices_sha256": "b"}},
        }
        with self.assertRaisesRegex(ValueError, "permutations differ"):
            replay_comparison(result, state, altered, state)

    def test_training_structure_uses_relation_centered_degree_correlations(self):
        data = tiny_data()
        data.train = ProcessedSplit(
            triples=torch.tensor([[0, 0, 1], [0, 0, 2], [1, 0, 1]]),
            confidence=torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64),
        )
        data.num_entities, data.num_relations = 3, 1
        original = training_structure(data)
        permuted = training_structure(data, torch.tensor([2, 0, 1]))
        self.assertAlmostEqual(original["head_log_out_degree_pearson"], 1.0)
        self.assertAlmostEqual(original["head_log_out_degree_within_relation_pearson"], 1.0)
        self.assertEqual(original["edge_groups"]["self_loop"]["mean_confidence"], 0.0)
        self.assertEqual(permuted["edge_groups"]["self_loop"]["mean_confidence"], 1.0)
        self.assertAlmostEqual(original["mean_confidence"], permuted["mean_confidence"])


if __name__ == "__main__":
    unittest.main()
