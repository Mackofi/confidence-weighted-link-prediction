"""Evaluate only frozen week-eleven checkpoints under the preregistered protocol."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import scipy
import torch
from pykeen.triples import CoreTriplesFactory
from scipy.optimize import least_squares
from scipy.special import expit

from research.week04_07_validation_diagnostics import (
    capture_filtered_ranks, edge_strata, paired_query_bootstrap, query_ndcg, subgroup_metrics,
)
from research.week11_lock import LOCK, all_runs, directory
from research.week11_train import PLAN_SHA256, ROOT, SEEDS, WEEK10_SHA256, digest, verify_inputs
from src.model import create_baseline_model
from src.processed import ProcessedSplit, TrainingData, load_training_data


OUTPUT = ROOT / "results" / "week11_final_evaluation.json"


def load_split(directory: Path, name: str, data: TrainingData) -> ProcessedSplit:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = directory / f"{name}.tsv"
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest["processed_sha256"][path.name]:
        raise ValueError(f"{path}: hash mismatch")
    reader = csv.reader(io.StringIO(content.decode("utf-8"), newline=""), delimiter="\t")
    if next(reader, None) != ["head", "relation", "tail", "confidence"]:
        raise ValueError(f"{path}: unexpected header")
    triples, values = [], []
    for line, row in enumerate(reader, 2):
        if len(row) != 4:
            raise ValueError(f"{path}:{line}: expected four columns")
        try:
            head, relation, tail = map(int, row[:3])
        except ValueError as error:
            raise ValueError(f"{path}:{line}: invalid triple ID") from error
        if not (0 <= head < data.num_entities and 0 <= tail < data.num_entities):
            raise ValueError(f"{path}:{line}: unknown entity")
        if not 0 <= relation < data.num_relations:
            raise ValueError(f"{path}:{line}: unknown relation")
        if manifest["has_confidence"]:
            value = float(row[3])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{path}:{line}: invalid confidence")
            values.append(value)
        elif row[3]:
            raise ValueError(f"{path}:{line}: unexpected confidence")
        triples.append((head, relation, tail))
    if len(triples) != manifest["prepared_triples"][name] or len(set(triples)) != len(triples):
        raise ValueError(f"{path}: incorrect count or duplicate triples")
    return ProcessedSplit(
        torch.tensor(triples, dtype=torch.long).reshape(-1, 3),
        torch.tensor(values, dtype=torch.float64) if manifest["has_confidence"] else None,
    )


def disjoint(*splits: ProcessedSplit) -> None:
    seen: set[tuple[int, int, int]] = set()
    for split in splits:
        rows = set(map(tuple, split.triples.tolist()))
        if seen & rows:
            raise ValueError("Processed splits overlap")
        seen.update(rows)


def positive_scores(model, triples: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        scores = torch.cat([model.score_hrt(batch).reshape(-1).cpu() for batch in triples.split(1024)])
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite positive scores")
    return scores.to(torch.float64).numpy()


def fit_calibration(scores: np.ndarray, confidence: np.ndarray) -> dict:
    scores = np.asarray(scores, dtype=np.float64)
    confidence = np.asarray(confidence, dtype=np.float64)
    if scores.ndim != 1 or scores.shape != confidence.shape or not len(scores):
        raise ValueError("Calibration scores and labels must be aligned nonempty vectors")
    if not np.isfinite(scores).all() or not np.isfinite(confidence).all():
        raise ValueError("Calibration inputs must be finite")
    if np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("Calibration labels must lie in [0,1]")
    center, scale, mean = float(scores.mean()), float(scores.std()), float(confidence.mean())
    if scale <= 0 or not math.isfinite(scale) or not 0 < mean < 1:
        raise ValueError("Degenerate calibration scores or mean confidence")
    standardized = (scores - center) / scale
    intercept = math.log(mean / (1 - mean))

    def residual(parameters: np.ndarray) -> np.ndarray:
        return expit(parameters[0] * standardized + parameters[1]) - confidence

    def jacobian(parameters: np.ndarray) -> np.ndarray:
        predictions = expit(parameters[0] * standardized + parameters[1])
        gradient = predictions * (1 - predictions)
        return np.column_stack((gradient * standardized, gradient))

    candidates = []
    for initial in (0.01, 0.1, 1.0, 10.0):
        fit = least_squares(
            residual, np.array([initial, intercept]), jac=jacobian,
            bounds=([1e-8, -30.0], [100.0, 30.0]), max_nfev=5000,
        )
        if fit.success and np.isfinite(fit.x).all() and np.isfinite(fit.fun).all():
            candidates.append((float(np.mean(fit.fun ** 2)), fit))
    if not candidates:
        raise RuntimeError("No calibration optimization start converged")
    mse, best = min(candidates, key=lambda item: item[0])
    slope, offset = map(float, best.x)
    return {
        "score_center": center, "score_scale": scale,
        "standardized_slope": slope, "standardized_intercept": offset,
        "raw_slope": slope / scale, "raw_intercept": offset - slope * center / scale,
        "calibration_mse": mse, "calibration_mean_confidence": mean,
        "observations": len(scores), "successful_starts": len(candidates),
        "at_bound": bool(slope <= 1.01e-8 or slope >= 99.99 or abs(offset) >= 29.99),
        "optimizer_status": int(best.status),
    }


def calibrated_metrics(fit: dict, scores: np.ndarray, confidence: np.ndarray) -> dict:
    predicted = expit(
        fit["standardized_slope"] * ((scores - fit["score_center"]) / fit["score_scale"])
        + fit["standardized_intercept"]
    )
    constant = fit["calibration_mean_confidence"]
    errors = predicted - confidence
    constant_errors = constant - confidence
    return {
        "mse": float(np.mean(errors ** 2)), "mae": float(np.mean(np.abs(errors))),
        "constant_mse": float(np.mean(constant_errors ** 2)),
        "constant_mae": float(np.mean(np.abs(constant_errors))),
        "test_observations": len(confidence),
    }


def confidence_strata(split: ProcessedSplit) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    if split.confidence is None or len(split.triples) != len(split.confidence):
        raise ValueError("Confidence strata require aligned labels")
    triples = list(map(tuple, split.triples.tolist()))
    values = split.confidence.tolist()
    high = [triple for triple, c in zip(triples, values, strict=True) if c > 0.85]
    low = [triple for triple, c in zip(triples, values, strict=True) if c <= 0.85]
    return high, low


def load_frozen_model(data: TrainingData, entry: dict):
    checkpoint_path = ROOT / entry["directory"] / "checkpoint.pt"
    if digest(checkpoint_path) != entry["checkpoint_sha256"]:
        raise ValueError(f"{checkpoint_path}: checkpoint changed after lock")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["config"] != entry["config"] or checkpoint["data_manifest_sha256"] != data.manifest_sha256:
        raise ValueError(f"{checkpoint_path}: checkpoint metadata differs from lock")
    factory = CoreTriplesFactory(
        mapped_triples=data.train.triples, num_entities=data.num_entities,
        num_relations=data.num_relations, create_inverse_triples=False,
    )
    config = entry["config"]
    model = create_baseline_model(config["model"], factory, config["embedding_dim"], config["seed"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def validate_lock(lock: dict) -> None:
    verify_inputs()
    if (
        lock["status"] != "frozen_before_test_evaluation"
        or lock["preregistration_sha256"] != PLAN_SHA256
        or lock["pretest_correction_sha256"] != digest(ROOT / "research" / "week11_pretest_correction.md")
        or lock["week10_selection_sha256"] != WEEK10_SHA256
        or lock["evaluation_source_sha256"] != digest(Path(__file__))
        or lock["evaluation_tests_sha256"] != digest(ROOT / "tests" / "test_week11_evaluation.py")
        or lock["lock_source_sha256"] != digest(ROOT / "research" / "week11_lock.py")
    ):
        raise ValueError("Frozen plan or evaluation implementation changed")
    expected = {f"{dataset}_{variant}_{seed}" for dataset, variant, seed in all_runs()}
    if set(lock["runs"]) != expected:
        raise ValueError("Locked checkpoint matrix is incomplete")
    selection = json.loads((ROOT / "results" / "week10_learning_rate_selection.json").read_text(encoding="utf-8"))
    for dataset, variant, seed in all_runs():
        key = f"{dataset}_{variant}_{seed}"
        entry = lock["runs"][key]
        expected_dir = directory(dataset, variant, seed, selection)
        if entry["directory"] != str(expected_dir.relative_to(ROOT)):
            raise ValueError(f"{key}: locked directory differs")
        for filename, hash_key in (
            ("result.json", "result_sha256"), ("checkpoint.pt", "checkpoint_sha256"),
            ("source_snapshot.zip", "source_snapshot_sha256"),
        ):
            if digest(expected_dir / filename) != entry[hash_key]:
                raise ValueError(f"{key}: {filename} changed after locking")


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    validate_lock(lock)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = {
        name: load_training_data(ROOT / "data" / "processed" / name)
        for name in ("cn15k", "fb15k237")
    }
    calibration = load_split(ROOT / "data" / "processed" / "cn15k", "validation_calibration", data["cn15k"])
    if len(calibration.triples) != 7340 or calibration.confidence is None:
        raise ValueError("Unexpected calibration split")
    disjoint(data["cn15k"].train, data["cn15k"].validation, calibration)
    select_queries = {(h, r) for h, r, _ in data["cn15k"].validation.triples.tolist()}
    if select_queries & {(h, r) for h, r, _ in calibration.triples.tolist()}:
        raise ValueError("Selection and calibration queries overlap")

    fits = {}
    for dataset, variant, seed in all_runs():
        if dataset != "cn15k":
            continue
        key = f"{dataset}_{variant}_{seed}"
        model = load_frozen_model(data[dataset], lock["runs"][key])
        fits[key] = fit_calibration(positive_scores(model, calibration.triples), calibration.confidence.numpy())
        print(f"Fitted calibration for {key}", flush=True)

    tests = {
        name: load_split(ROOT / "data" / "processed" / name, "test", data[name])
        for name in data
    }
    if len(tests["cn15k"].triples) != 17077 or len(tests["fb15k237"].triples) != 20438:
        raise ValueError("Unexpected test coverage")
    disjoint(data["cn15k"].train, data["cn15k"].validation, calibration, tests["cn15k"])
    disjoint(data["fb15k237"].train, data["fb15k237"].validation, tests["fb15k237"])

    evaluation_data = {}
    for name in data:
        known = [data[name].train.triples, data[name].validation.triples]
        if name == "cn15k":
            known.append(calibration.triples)
        evaluation_data[name] = TrainingData(
            train=ProcessedSplit(torch.cat(known), None), validation=tests[name],
            dataset=name, num_entities=data[name].num_entities,
            num_relations=data[name].num_relations, manifest_sha256=data[name].manifest_sha256,
        )
    summaries, query_results = {}, {}
    for dataset, variant, seed in all_runs():
        key = f"{dataset}_{variant}_{seed}"
        model = load_frozen_model(data[dataset], lock["runs"][key])
        evaluation = evaluation_data[dataset]
        ranking, ranks = capture_filtered_ranks(model, evaluation)
        expected_triples = len(tests[dataset].triples)
        row = {
            "filtered_ranking": ranking, "test_triples": expected_triples,
            "test_ranks_per_side": expected_triples, "test_ranks_both": expected_triples * 2,
            "checkpoint_sha256": lock["runs"][key]["checkpoint_sha256"],
        }
        if dataset == "cn15k":
            values = query_ndcg(model, evaluation)
            distinct = [value for value, flag in values.values() if flag]
            if len(values) != 11129 or len(distinct) != 1723:
                raise ValueError(f"{key}: unexpected confidence-query denominator")
            row["confidence_ranking"] = {
                "all_queries": len(values),
                "all_ndcg_at_10": math.fsum(value for value, _ in values.values()) / len(values),
                "distinct_confidence_queries": len(distinct),
                "distinct_confidence_ndcg_at_10": math.fsum(distinct) / len(distinct),
            }
            query_results[key] = values
            test_confidence = tests[dataset].confidence
            if test_confidence is None:
                raise ValueError("Missing test confidence")
            high, low = confidence_strata(tests[dataset])
            structural = edge_strata(data[dataset].train.triples, tests[dataset].triples)
            row["subgroups"] = {
                "confidence_gt_0.85": subgroup_metrics(high, ranks),
                "confidence_le_0.85": subgroup_metrics(low, ranks),
                "nonself_no_reverse_training": subgroup_metrics(structural["other_non_self_loop"], ranks),
            }
            row["calibration_fit"] = fits[key]
            row["calibration_test"] = calibrated_metrics(
                fits[key], positive_scores(model, tests[dataset].triples), test_confidence.numpy()
            )
        summaries[key] = row
        print(f"Evaluated frozen {key}", flush=True)

    comparisons = {}
    for variant, baseline in (
        ("d1", "d0"), ("d1", "d2"), ("d1", "d2s"), ("d1", "d3"),
        ("d2", "d0"), ("d2s", "d0"), ("d3", "d0"), ("t1", "t0"),
    ):
        differences = []
        bootstrap = {}
        for seed in SEEDS:
            left = f"cn15k_{baseline}_{seed}"
            right = f"cn15k_{variant}_{seed}"
            differences.append(
                summaries[right]["confidence_ranking"]["distinct_confidence_ndcg_at_10"]
                - summaries[left]["confidence_ranking"]["distinct_confidence_ndcg_at_10"]
            )
            bootstrap_result = paired_query_bootstrap(
                query_results[left], query_results[right], resamples=2000, seed=110000 + seed
            )
            bootstrap_result["mean_variant_minus_baseline"] = bootstrap_result.pop("mean_d1_minus_d0")
            bootstrap[str(seed)] = bootstrap_result
        comparisons[f"{variant}_minus_{baseline}"] = {
            "per_seed": dict(zip(map(str, SEEDS), differences, strict=True)),
            "mean": statistics.mean(differences), "sample_std": statistics.stdev(differences),
            "paired_query_bootstrap": bootstrap,
        }
    output = {
        "status": "final_test_evaluation", "lock_sha256": digest(LOCK),
        "preregistration_sha256": PLAN_SHA256,
        "pretest_correction_sha256": lock["pretest_correction_sha256"],
        "evaluation_source_sha256": digest(Path(__file__)),
        "environment": {
            "python": sys.version.splitlines()[0], "torch": str(torch.__version__),
            "scipy": scipy.__version__, "numpy": np.__version__, "device": "cpu",
            "threads": 4,
        },
        "coverage": {"cn15k_test": 17077, "fb15k237_test": 20438, "fb15k237_oov_excluded": 28},
        "runs": summaries, "comparisons": comparisons,
        "limitations": [
            "Three paired seeds do not characterize all training or split variation.",
            "Query bootstrap is conditional on fitted models and ignores graph dependence.",
            "Confidence estimates apply to observed positives, not truth probabilities over all candidates.",
            "Unknown candidates have zero evaluation gain but are not verified negatives.",
        ],
    }
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(output, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Saved final evaluation to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
