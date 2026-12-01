"""Verify and compare the predeclared week-eight validation-only pilots."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from zipfile import ZipFile

import torch
from pykeen.triples import CoreTriplesFactory

from research.week04_07_validation_diagnostics import (
    ARCHIVE,
    ARCHIVE_SHA256,
    DATA_DIR,
    ROOT,
    STRATA,
    assert_close,
    capture_filtered_ranks,
    edge_strata,
    paired_query_bootstrap,
    query_ndcg,
    sha256,
    subgroup_metrics,
)
from src.model import BaselineModel, create_baseline_model
from src.processed import TrainingData, load_training_data
from src.train_distmult import normalize_training_confidence, relation_permutation


def directory_for(seed: int, weighting: str) -> Path:
    if seed == 42 and weighting in {"uniform", "confidence"}:
        prefix = "week07"
    elif weighting in {"uniform", "confidence"}:
        prefix = "week07_review"
    else:
        prefix = "week08"
    return ROOT / "results" / f"{prefix}_cn15k_distmult_{weighting}_gpu_seed{seed}_e20"


def read_pilot(
    directory: Path, data: TrainingData, seed: int, weighting: str
) -> tuple[dict, dict[str, torch.Tensor]]:
    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    config = result["config"]
    if (
        result["status"] != "validation_only_pilot"
        or result["dataset"] != "cn15k"
        or result["model"] != "distmult"
        or result["data_manifest_sha256"] != data.manifest_sha256
        or config["seed"] != seed
        or config["weighting"] != weighting
        or config["epochs"] != 20
    ):
        raise ValueError(f"{directory}: unexpected pilot metadata")
    checkpoint_path = directory / "checkpoint.pt"
    if sha256(checkpoint_path) != result["checkpoint_sha256"]:
        raise ValueError(f"{directory}: checkpoint SHA-256 mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["config"] != config or checkpoint["data_manifest_sha256"] != data.manifest_sha256:
        raise ValueError(f"{directory}: checkpoint metadata mismatch")
    state = checkpoint["model_state_dict"]
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError(f"{directory}: checkpoint contains non-finite parameters")

    snapshot = directory / "source_snapshot.zip"
    if "source_snapshot_sha256" in result:
        expected_archive = result["source_snapshot_sha256"]
    elif seed == 42 and weighting in {"uniform", "confidence"}:
        snapshot, expected_archive = ARCHIVE, ARCHIVE_SHA256
    else:
        raise ValueError(f"{directory}: no verifiable source archive")
    if sha256(snapshot) != expected_archive:
        raise ValueError(f"{directory}: source archive SHA-256 mismatch")
    with ZipFile(snapshot) as archive:
        if set(archive.namelist()) != set(result["source_sha256"]):
            raise ValueError(f"{directory}: source archive entries do not match")
        for name, expected in result["source_sha256"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"{directory}: source hash mismatch for {name}")

    if weighting == "relation_permuted":
        confidence = data.train.confidence
        if confidence is None:
            raise ValueError("D2 requires training confidences")
        weights, mean = normalize_training_confidence(confidence, len(data.train.triples))
        permutation = result["positive_weighting"]["permutation"]
        expected_seed = config.get("permutation_seed")
        if expected_seed is None:
            expected_seed = seed + 300_000
        indices = relation_permutation(data.train.triples[:, 1], expected_seed)
        if not torch.equal(indices.sort().values, torch.arange(len(indices))):
            raise ValueError(f"{directory}: mapping is not bijective")
        if not torch.equal(data.train.triples[indices, 1], data.train.triples[:, 1]):
            raise ValueError(f"{directory}: mapping crosses relations")
        expected_permutation = {
            "seed": expected_seed,
            "source_indices_sha256": hashlib.sha256(
                ",".join(map(str, indices.tolist())).encode("ascii")
            ).hexdigest(),
            "moved_indices": int((indices != torch.arange(len(indices))).sum().item()),
            "changed_confidences": int((confidence[indices] != confidence).sum().item()),
            "changed_weights": int((weights[indices] != weights).sum().item()),
        }
        if permutation != expected_permutation:
            raise ValueError(f"{directory}: saved permutation metadata do not match reconstruction")
        assert_close(mean, result["positive_weighting"]["train_mean_confidence"], "training mean")
    return result, state


def paired_config(config: dict) -> dict:
    return {key: value for key, value in config.items() if key not in {"weighting", "permutation_seed"}}


def summarize_pilot(directory: Path, result: dict) -> dict:
    selection = next(
        row["validation"]["confidence_ranking"]
        for row in result["history"]
        if row["epoch"] == result["best_epoch"]
    )
    assert_close(
        selection["distinct_confidence_ndcg_at_10"],
        result["best_validation_metric"],
        f"{directory}: best selection metric",
    )
    return {
        "result_path": str(directory.relative_to(ROOT) / "result.json"),
        "result_sha256": sha256(directory / "result.json"),
        "checkpoint_sha256": result["checkpoint_sha256"],
        "source_sha256": result["source_sha256"],
        "source_snapshot_sha256": result.get("source_snapshot_sha256", ARCHIVE_SHA256),
        "best_epoch": result["best_epoch"],
        "confidence_ranking": selection,
        "filtered_validation_ranking": result["filtered_validation_ranking"],
        "positive_weighting": result["positive_weighting"],
        "elapsed_seconds": result["elapsed_seconds"],
        "peak_gpu_allocated_bytes": result["peak_gpu_allocated_bytes"],
    }


def evaluate_pilot(
    result: dict, state: dict[str, torch.Tensor], data: TrainingData
) -> tuple[dict, dict]:
    config = result["config"]
    factory = CoreTriplesFactory(
        mapped_triples=data.train.triples,
        num_entities=data.num_entities,
        num_relations=data.num_relations,
        create_inverse_triples=False,
    )
    model: BaselineModel = create_baseline_model(
        "distmult", factory, config["embedding_dim"], config["seed"]
    )
    model.load_state_dict(state)
    values = query_ndcg(model, data)
    all_values = [value for value, _ in values.values()]
    distinct = [value for value, is_distinct in values.values() if is_distinct]
    if not all_values or not distinct:
        raise ValueError("No validation queries or no distinct-confidence queries")
    ndcg = {
        "all_queries": len(all_values),
        "all_ndcg_at_10": math.fsum(all_values) / len(all_values),
        "distinct_confidence_queries": len(distinct),
        "distinct_confidence_ndcg_at_10": math.fsum(distinct) / len(distinct),
    }
    original = next(
        row["validation"]["confidence_ranking"]
        for row in result["history"]
        if row["epoch"] == result["best_epoch"]
    )
    for metric, actual in ndcg.items():
        assert_close(actual, original[metric], f"recomputed {metric}")
    ranking, ranks = capture_filtered_ranks(model, data)
    for side, metrics in ranking.items():
        for metric, actual in metrics.items():
            assert_close(actual, result["filtered_validation_ranking"][side][metric], f"{side} {metric}")
    groups = edge_strata(data.train.triples, data.validation.triples)
    combined = subgroup_metrics(sum(groups.values(), []), ranks)
    for side, metrics in ranking.items():
        for metric, actual in metrics.items():
            assert_close(combined[side][metric], actual, f"captured {side} {metric}")
    return values, {name: subgroup_metrics(groups[name], ranks) for name in STRATA}


def replay_comparison(
    original: dict, original_state: dict[str, torch.Tensor],
    repeat: dict, repeat_state: dict[str, torch.Tensor],
) -> dict:
    if paired_config(original["config"]) != paired_config(repeat["config"]):
        raise ValueError("Replay configuration differs beyond weighting and permutation seed")
    if original["config"]["weighting"] != repeat["config"]["weighting"]:
        raise ValueError("Replay weighting differs")
    if original["config"]["weighting"] == "relation_permuted" and (
        original["positive_weighting"]["permutation"] != repeat["positive_weighting"]["permutation"]
    ):
        raise ValueError("Replay permutations differ")
    if original_state.keys() != repeat_state.keys():
        raise ValueError("Replay checkpoint tensor names differ")
    max_difference = max(
        float((original_state[key] - repeat_state[key]).abs().max().item())
        for key in original_state
    )
    return {
        "identical_history": original["history"] == repeat["history"],
        "identical_selected_epoch": original["best_epoch"] == repeat["best_epoch"],
        "identical_filtered_metrics": original["filtered_validation_ranking"] == repeat["filtered_validation_ranking"],
        "identical_checkpoint_tensors": all(
            torch.equal(original_state[key], repeat_state[key]) for key in original_state
        ),
        "max_absolute_parameter_difference": max_difference,
    }


def training_structure(data: TrainingData, indices: torch.Tensor | None = None) -> dict:
    confidence = data.train.confidence
    if confidence is None or len(confidence) != len(data.train.triples):
        raise ValueError("Training structure analysis requires aligned confidences")
    if indices is not None:
        confidence = confidence[indices]
    triples = data.train.triples
    relations = triples[:, 1]
    relation_counts = torch.bincount(relations, minlength=data.num_relations)

    def residuals(values: torch.Tensor) -> torch.Tensor:
        means = torch.bincount(relations, weights=values, minlength=data.num_relations)
        means = means / relation_counts.clamp_min(1)
        return values - means[relations]

    def correlation(left: torch.Tensor, right: torch.Tensor) -> float:
        left, right = left - left.mean(), right - right.mean()
        denominator = (left.square().sum() * right.square().sum()).sqrt()
        if denominator.item() == 0:
            raise ValueError("Degree-confidence correlation requires variation in both variables")
        return float(((left * right).sum() / denominator).item())

    head_degree = torch.bincount(triples[:, 0], minlength=data.num_entities)[triples[:, 0]].double().log1p()
    tail_degree = torch.bincount(triples[:, 2], minlength=data.num_entities)[triples[:, 2]].double().log1p()
    self_loop = triples[:, 0] == triples[:, 2]
    groups = {}
    for name, mask in (("self_loop", self_loop), ("non_self_loop", ~self_loop)):
        count = int(mask.sum().item())
        groups[name] = {
            "triples": count,
            "mean_confidence": float(confidence[mask].mean().item()) if count else None,
        }
    return {
        "triples": len(triples),
        "mean_confidence": float(confidence.mean().item()),
        "head_log_out_degree_pearson": correlation(head_degree, confidence),
        "tail_log_in_degree_pearson": correlation(tail_degree, confidence),
        "head_log_out_degree_within_relation_pearson": correlation(
            residuals(head_degree), residuals(confidence)
        ),
        "tail_log_in_degree_within_relation_pearson": correlation(
            residuals(tail_degree), residuals(confidence)
        ),
        "edge_groups": groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "week08_validation_analysis.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = load_training_data(DATA_DIR)
    runs = {}
    states = {}
    directories = {}
    for seed in (42, 43, 44):
        for weighting in ("uniform", "confidence", "relation_permuted"):
            key = f"{weighting}_{seed}"
            directory = directory_for(seed, weighting)
            runs[key], states[key] = read_pilot(directory, data, seed, weighting)
            directories[key] = directory
            if weighting == "relation_permuted" and runs[key]["config"]["permutation_seed"] is not None:
                raise ValueError(f"{key}: expected the default permutation seed")
        base = runs[f"uniform_{seed}"]
        for weighting in ("confidence", "relation_permuted"):
            other = runs[f"{weighting}_{seed}"]
            if paired_config(base["config"]) != paired_config(other["config"]):
                raise ValueError(f"Seed {seed}: paired configurations differ beyond weighting")
            if base["history"][0] != other["history"][0]:
                raise ValueError(f"Seed {seed}: paired initial validation differs")
    extras = {
        "relation_permuted_42_perm400042": ("relation_permuted", "week08_cn15k_distmult_relation_permuted_gpu_seed42_perm400042_e20"),
        "relation_permuted_42_perm500042": ("relation_permuted", "week08_cn15k_distmult_relation_permuted_gpu_seed42_perm500042_e20"),
        "relation_permuted_42_repeat": ("relation_permuted", "week08_cn15k_distmult_relation_permuted_gpu_seed42_e20_repeat"),
        "confidence_42_reference": ("confidence", "week08_cn15k_distmult_confidence_gpu_seed42_e20_reference"),
    }
    for key, (weighting, name) in extras.items():
        directory = ROOT / "results" / name
        runs[key], states[key] = read_pilot(directory, data, 42, weighting)
        directories[key] = directory
        if paired_config(runs["uniform_42"]["config"]) != paired_config(runs[key]["config"]):
            raise ValueError(f"{key}: settings differ beyond weighting and permutation seed")
        if runs["uniform_42"]["history"][0] != runs[key]["history"][0]:
            raise ValueError(f"{key}: initial validation differs")
    for key, expected in (
        ("relation_permuted_42_perm400042", 400042),
        ("relation_permuted_42_perm500042", 500042),
    ):
        if runs[key]["config"]["permutation_seed"] != expected:
            raise ValueError(f"{key}: unexpected explicit permutation seed")

    analyses = {key: summarize_pilot(directories[key], result) for key, result in runs.items()}
    paired = {}
    epoch_curves = {}
    for seed in (42, 43, 44):
        curves = {
            weighting: {
                row["epoch"]: row["selection_metric"]
                for row in runs[f"{weighting}_{seed}"]["history"]
                if row["epoch"] > 0 and "selection_metric" in row
            }
            for weighting in ("uniform", "confidence", "relation_permuted")
        }
        common_epochs = set.intersection(*(set(curve) for curve in curves.values()))
        if common_epochs != {5, 10, 15, 20}:
            raise ValueError(f"Seed {seed}: unexpected common validation epochs {common_epochs}")
        epoch_curves[str(seed)] = [
            {"epoch": epoch, **{name: curve[epoch] for name, curve in curves.items()}}
            for epoch in sorted(common_epochs)
        ]
        values = {}
        for weighting in ("confidence", "relation_permuted"):
            key = f"{weighting}_{seed}"
            values[weighting], analyses[key]["edge_strata"] = evaluate_pilot(runs[key], states[key], data)
            print(f"Reproduced {key} validation metrics and full-filter strata", flush=True)
        comparison = paired_query_bootstrap(
            values["relation_permuted"], values["confidence"],
            resamples=2000, seed=80_000 + seed,
        )
        comparison["mean_d1_minus_d2"] = comparison.pop("mean_d1_minus_d0")
        paired[str(seed)] = comparison
    for key in extras:
        _, analyses[key]["edge_strata"] = evaluate_pilot(runs[key], states[key], data)
        print(f"Reproduced {key} validation metrics and full-filter strata", flush=True)
    structures = {"confidence": training_structure(data)}
    for permutation_seed in (300042, 300043, 300044, 400042, 500042):
        indices = relation_permutation(data.train.triples[:, 1], permutation_seed)
        structures[str(permutation_seed)] = training_structure(data, indices)
    output = {
        "status": "exploratory_validation_selection_only",
        "data_manifest_sha256": data.manifest_sha256,
        "analysis_source_sha256": sha256(Path(__file__)),
        "shared_diagnostic_source_sha256": sha256(ROOT / "research" / "week04_07_validation_diagnostics.py"),
        "evaluation_source_sha256": {
            name: sha256(ROOT / "src" / name)
            for name in ("model.py", "metrics.py", "processed.py", "train_distmult.py")
        },
        "environment": {
            "torch": str(torch.__version__),
            "pykeen": importlib.metadata.version("pykeen"),
            "device": "cpu",
            "threads": 4,
        },
        "runs": analyses,
        "paired_distinct_query_bootstrap_d1_minus_d2": paired,
        "epoch_matched_selection_ndcg": epoch_curves,
        "training_confidence_structure": structures,
        "replays": {
            "permuted_42": replay_comparison(
                runs["relation_permuted_42"], states["relation_permuted_42"],
                runs["relation_permuted_42_repeat"], states["relation_permuted_42_repeat"],
            ),
            "confidence_42": replay_comparison(
                runs["confidence_42"], states["confidence_42"],
                runs["confidence_42_reference"], states["confidence_42_reference"],
            ),
        },
        "limitations": [
            "Validation also selected the checkpoints; bootstrap conditions on selected checkpoints.",
            "Graph queries may be dependent; the bootstrap does not prove a test-set effect.",
            "D2 preserves within-relation weight multisets, not confidence-structure associations.",
            "The few shuffled controls are not a formal permutation test.",
            "Subgroup ranks use train plus all validation-selection positives for filtering.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(output, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Saved validation-only analysis to {args.output}", flush=True)


if __name__ == "__main__":
    main()
