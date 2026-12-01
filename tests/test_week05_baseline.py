import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from pykeen.triples import CoreTriplesFactory

from research.week04_benchmark_audit import parse_split
from src.metrics import confidence_ranking, filtered_ranking, graded_ndcg
from src.model import DistMultWithBias, TransEWithBias
from src.prepare_data import prepare_splits, write_prepared
from src.processed import load_training_data
from src.train_distmult import (
    BaselineConfig,
    FilteredNegativeSampler,
    fit_baseline,
    resolve_device,
)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.train = torch.tensor([[0, 0, 1], [0, 0, 2]], dtype=torch.long)
        factory = CoreTriplesFactory(
            mapped_triples=self.train, num_entities=4, num_relations=1, create_inverse_triples=False
        )
        self.model = DistMultWithBias(factory, embedding_dim=4, seed=42)
        with torch.no_grad():
            self.model.bias.fill_(0.25)

    def test_device_selection_requires_rocm_or_cuda_when_explicit_and_auto_detects_it(self):
        with patch("src.train_distmult._get_cuda_device", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "CUDA/ROCm"):
                resolve_device("cuda")
            self.assertEqual(resolve_device("auto"), torch.device("cpu"))

        with patch(
            "src.train_distmult._get_cuda_device", return_value=torch.device("cuda")
        ):
            self.assertEqual(resolve_device("auto"), torch.device("cuda"))

    def test_candidate_scores_match_triple_scores_and_slicing(self):
        triples = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]])
        expected = self.model.score_hrt(triples).reshape(-1)
        torch.testing.assert_close(self.model.score_t(torch.tensor([[0, 0]])).reshape(-1), expected)
        torch.testing.assert_close(
            self.model.score_t(torch.tensor([[0, 0]]), slice_size=2).reshape(-1), expected
        )
        torch.testing.assert_close(
            self.model.score_h(torch.tensor([[0, 0]])).reshape(-1), expected
        )
        torch.testing.assert_close(
            self.model.score_r(torch.tensor([[0, 1]])).reshape(-1),
            self.model.score_hrt(torch.tensor([[0, 0, 1]])).reshape(-1),
        )
        torch.testing.assert_close(
            self.model.score_t(torch.tensor([[0, 0]]), tails=torch.tensor([[3, 1]])).reshape(-1),
            expected[torch.tensor([3, 1])],
        )

    def test_transe_candidate_scores_match_triples_and_slicing(self):
        factory = CoreTriplesFactory(
            mapped_triples=self.train, num_entities=4, num_relations=1, create_inverse_triples=False
        )
        model = TransEWithBias(factory, embedding_dim=4, seed=42)
        with torch.no_grad():
            model.bias.fill_(0.25)
        tails = torch.tensor([[0, 0, i] for i in range(4)])
        heads = torch.tensor([[i, 0, 1] for i in range(4)])
        tail_scores = model.score_hrt(tails).reshape(-1)
        head_scores = model.score_hrt(heads).reshape(-1)
        torch.testing.assert_close(model.score_t(torch.tensor([[0, 0]])).reshape(-1), tail_scores)
        torch.testing.assert_close(
            model.score_t(torch.tensor([[0, 0]]), slice_size=2).reshape(-1), tail_scores
        )
        torch.testing.assert_close(model.score_h(torch.tensor([[0, 1]])).reshape(-1), head_scores)
        torch.testing.assert_close(
            model.score_h(torch.tensor([[0, 1]]), heads=torch.tensor([[3, 1]])).reshape(-1),
            head_scores[torch.tensor([3, 1])],
        )
        torch.testing.assert_close(
            model.score_r(torch.tensor([[0, 1]])).reshape(-1),
            model.score_hrt(torch.tensor([[0, 0, 1]])).reshape(-1),
        )

    def test_sampler_rejects_training_positives_and_is_reproducible(self):
        sampler = FilteredNegativeSampler(self.train, 4, 1)
        sample = sampler.sample(self.train, 20, torch.Generator().manual_seed(7))
        repeat = sampler.sample(self.train, 20, torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(sample, repeat))
        known = set(map(tuple, self.train.tolist()))
        for original, row in zip(self.train.tolist(), sample.tolist(), strict=True):
            for negative in row:
                self.assertNotIn(tuple(negative), known)
                self.assertEqual(negative[1], original[1])
                self.assertEqual(sum(a != b for a, b in zip(original, negative, strict=True)), 1)

    def test_sampler_resolves_last_round_or_reports_saturation(self):
        sampler = FilteredNegativeSampler(torch.tensor([[0, 0, 0]]), 2, 1)
        with patch("src.train_distmult.torch.randint", side_effect=[torch.tensor([0]), torch.tensor([1])]):
            sample = sampler.sample(torch.tensor([[0, 0, 0]]), 1, torch.Generator(), max_rounds=1)
        self.assertEqual(sample.tolist(), [[[1, 0, 0]]])
        saturated = FilteredNegativeSampler(torch.tensor([[0, 0, 0]]), 1, 1)
        with self.assertRaisesRegex(RuntimeError, "Unable to generate"):
            saturated.sample(torch.tensor([[0, 0, 0]]), 1, torch.Generator(), max_rounds=2)

    def test_sampler_preserves_endpoint_choice_on_retry(self):
        sampler = FilteredNegativeSampler(torch.tensor([[0, 0, 0]]), 3, 1)
        draws = [torch.tensor([0]), torch.tensor([0]), torch.tensor([2])]
        with patch("src.train_distmult.torch.randint", side_effect=draws) as randint:
            sample = sampler.sample(torch.tensor([[0, 0, 0]]), 1, torch.Generator(), max_rounds=2)
        self.assertEqual(sample.tolist(), [[[2, 0, 0]]])
        self.assertEqual(randint.call_count, 3)

    def test_ndcg_averages_a_tie_crossing_the_cutoff(self):
        scores = torch.tensor([4.0, 3.0, 3.0, 1.0])
        actual = graded_ndcg(scores, [1, 2], [1.0, 0.5], cutoff=2)
        discount_at_two = 1 / math.log2(3)
        expected = (1.5 / 2 * discount_at_two) / (1 + 0.5 * discount_at_two)
        self.assertAlmostEqual(actual, expected)
        with self.assertRaisesRegex(ValueError, "masked"):
            graded_ndcg(torch.tensor([0.0, -torch.inf]), [1], [1.0])

    def test_confidence_ranking_removes_known_training_answers(self):
        model = Mock()
        model.score_t.return_value = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        training = torch.tensor([[0, 0, 0]])
        validation = torch.tensor([[0, 0, 1], [0, 0, 2]])
        result = confidence_ranking(model, training, validation, torch.tensor([0.8, 0.2]))
        self.assertAlmostEqual(result["distinct_confidence_ndcg_at_10"], 1.0)
        self.assertEqual(result["distinct_confidence_queries"], 1)

    def test_filtered_ranks_match_manual_realistic_ranks(self):
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()
        validation = torch.tensor([[0, 0, 3], [1, 0, 3]], dtype=torch.long)
        result = filtered_ranking(self.model, self.train, validation, batch_size=2)
        known = set(map(tuple, torch.cat([self.train, validation]).tolist()))
        for side in ("head", "tail"):
            ranks = []
            for head, relation, tail in validation.tolist():
                if side == "head":
                    scores = self.model.score_h(torch.tensor([[relation, tail]])).reshape(-1)
                    target = head
                    alternatives = [h for h, r, t in known if r == relation and t == tail and h != head]
                else:
                    scores = self.model.score_t(torch.tensor([[head, relation]])).reshape(-1)
                    target = tail
                    alternatives = [t for h, r, t in known if h == head and r == relation and t != tail]
                true = scores[target].item()
                scores[alternatives] = -torch.inf
                higher = int((scores > true).sum())
                ties = int((scores == true).sum())
                ranks.append(1 + higher + (ties - 1) / 2)
            self.assertAlmostEqual(result[side]["mrr"], sum(1 / rank for rank in ranks) / len(ranks))
            for k in (1, 3, 10):
                self.assertAlmostEqual(
                    result[side][f"hits_at_{k}"], sum(rank <= k for rank in ranks) / len(ranks)
                )
            self.assertEqual(result[side]["ranks"], len(ranks))
        expected_both = (result["head"]["mrr"] + result["tail"]["mrr"]) / 2
        self.assertAlmostEqual(result["both"]["mrr"], expected_both)
        self.assertEqual(result["both"]["ranks"], 2 * len(validation))

    def test_filtered_ranking_rejects_nonfinite_unknown_candidate_scores(self):
        training = torch.tensor([[0, 0, 1], [1, 0, 2], [2, 0, 3], [7, 0, 4]])
        validation = torch.tensor([[0, 0, 3], [1, 0, 4], [2, 0, 5]])
        factory = CoreTriplesFactory(
            mapped_triples=training, num_entities=8, num_relations=1, create_inverse_triples=False
        )
        model = DistMultWithBias(factory, embedding_dim=4, seed=42)
        with torch.no_grad():
            next(model.entity_representations[0].parameters())[7].fill_(float("nan"))
        with self.assertRaisesRegex(RuntimeError, "non-finite candidate scores"):
            filtered_ranking(model, training, validation)

    def test_finite_parameters_that_overflow_candidate_scores_are_rejected(self):
        factory = CoreTriplesFactory(
            mapped_triples=self.train, num_entities=4, num_relations=1, create_inverse_triples=False
        )
        for cls, magnitude in ((DistMultWithBias, 1e20), (TransEWithBias, 3e38)):
            with self.subTest(model=cls.__name__):
                model = cls(factory, embedding_dim=4, seed=42)
                with torch.no_grad():
                    next(model.entity_representations[0].parameters()).fill_(magnitude)
                    next(model.relation_representations[0].parameters()).fill_(magnitude)
                    self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
                    with self.assertRaisesRegex(RuntimeError, "non-finite candidate scores"):
                        model.score_t(torch.tensor([[0, 0]]))

    def test_all_candidate_directions_reject_nan_and_infinities(self):
        factory = CoreTriplesFactory(
            mapped_triples=self.train, num_entities=4, num_relations=1, create_inverse_triples=False
        )
        for cls in (DistMultWithBias, TransEWithBias):
            for direction in ("score_h", "score_t", "score_r"):
                for bad_value in (float("nan"), float("inf"), -float("inf")):
                    with self.subTest(model=cls.__name__, direction=direction, bad_value=bad_value):
                        model = cls(factory, embedding_dim=4, seed=42)
                        with torch.no_grad():
                            entities = next(model.entity_representations[0].parameters())
                            relations = next(model.relation_representations[0].parameters())
                            entities.fill_(1)
                            relations.fill_(1)
                            (relations[0] if direction == "score_r" else entities[3]).fill_(bad_value)
                            with self.assertRaisesRegex(RuntimeError, "non-finite candidate scores"):
                                getattr(model, direction)(torch.tensor([[0, 0]]))

    def test_training_loader_never_requires_test_or_calibration_files(self):
        source = {
            "train": parse_split(b"a\tr\tb\t0.8\nb\tr\ta\t0.4\n", True, "train"),
            "validation": parse_split(b"a\tr\ta\t0.3\nb\tr\tb\t0.9\n", True, "validation"),
            "test": parse_split(b"a\tr\ta\t1.0\n", True, "test"),
        }
        prepared = prepare_splits(source)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_prepared("cn15k", prepared, output)
            (output / "test.tsv").unlink()
            (output / "validation_calibration.tsv").unlink()
            loaded = load_training_data(output)
            self.assertGreater(len(loaded.validation.triples), 0)
            self.assertEqual(loaded.train.confidence.tolist(), [0.8, 0.4])
            self.assertEqual(loaded.validation.confidence.tolist(), [0.3, 0.9])
            with (output / "train.tsv").open("a", encoding="utf-8") as file:
                file.write("0\t0\t0\t0.1\n")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_training_data(output)

    def test_tiny_end_to_end_training_is_deterministic_and_uniform(self):
        source = {
            "train": parse_split(
                b"a\tr\tb\t0.8\nb\tr\ta\t0.4\nb\tr\tc\t0.6\nc\tr\tb\t0.2\n",
                True,
                "train",
            ),
            "validation": parse_split(b"a\tr\ta\t0.9\na\tr\tc\t0.3\n", True, "validation"),
            "test": parse_split(b"c\tr\ta\t0.5\n", True, "test"),
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_prepared("cn15k", prepare_splits(source), output)
            (output / "test.tsv").unlink()
            (output / "validation_calibration.tsv").unlink()
            data = load_training_data(output)
            config = BaselineConfig(
                embedding_dim=4, batch_size=2, negatives_per_positive=2,
                epochs=1, validation_interval=1, threads=1,
            )
            result, state = fit_baseline(data, config)
            data.train.confidence = data.train.confidence.flip(0)
            repeated, repeated_state = fit_baseline(data, config)
            self.assertEqual(result["history"], repeated["history"])
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(result["status"], "validation_only_pilot")
            for key in state:
                torch.testing.assert_close(state[key], repeated_state[key], rtol=0, atol=0)

    def test_binary_baselines_select_on_filtered_mrr_without_test_data(self):
        source = {
            "train": parse_split(b"a\tr\tb\nb\tr\ta\nb\tr\tc\nc\tr\tb\n", False, "train"),
            "validation": parse_split(b"a\tr\ta\na\tr\tc\n", False, "validation"),
            "test": parse_split(b"c\tr\ta\n", False, "test"),
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_prepared("fb15k237", prepare_splits(source), output)
            (output / "test.tsv").unlink()
            (output / "validation_calibration.tsv").unlink()
            data = load_training_data(output)
            for name in ("distmult", "transe"):
                with self.subTest(model=name):
                    config = BaselineConfig(
                        model=name, embedding_dim=4, batch_size=2, negatives_per_positive=2,
                        epochs=1, validation_interval=1, threads=1,
                    )
                    result, _ = fit_baseline(data, config)
                    self.assertEqual(result["dataset"], "fb15k237")
                    self.assertEqual(result["selection_metric_name"], "filtered_validation_mrr")
                    self.assertEqual(result["best_validation_metric"],
                                     result["history"][-1]["validation"]["filtered_ranking"]["both"]["mrr"])


if __name__ == "__main__":
    unittest.main()
