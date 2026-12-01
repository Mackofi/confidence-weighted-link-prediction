"""Verify and compare the predeclared week-nine validation-only pilots."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import math
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import torch
from pykeen.triples import CoreTriplesFactory

from research.week04_07_validation_diagnostics import (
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
from research.week08_validation_analysis import (
    directory_for,
    read_pilot,
    summarize_pilot,
    training_structure,
)
from src.model import BaselineModel, create_baseline_model
from src.processed import TrainingData, load_training_data
from src.train_distmult import (
    BaselineConfig,
    FilteredNegativeSampler,
    _encode,
    normalize_training_confidence,
    relation_permutation,
    validate_training_confidence,
)


VARIANTS = {
    "d0": ("distmult", "uniform", "classification"),
    "d1": ("distmult", "confidence", "classification"),
    "d2": ("distmult", "relation_permuted", "classification"),
    "d2s": ("distmult", "relation_loop_permuted", "classification"),
    "d3": ("distmult", "uniform", "confidence_regression"),
    "t0": ("transe", "uniform", "classification"),
    "t1": ("transe", "confidence", "classification"),
}
SOURCES = ("train_distmult.py", "model.py", "metrics.py", "processed.py")


def new_directory(variant: str, seed: int, suffix: str = "") -> Path:
    model, weighting, objective = VARIANTS[variant]
    label = "confidence_regression" if objective == "confidence_regression" else weighting
    return ROOT / "results" / f"week09_cn15k_{model}_{label}_gpu_seed{seed}{suffix}_e20_v2"


def loop_groups(training: torch.Tensor) -> torch.Tensor:
    return 2 * training[:, 1] + (training[:, 0] == training[:, 2]).long()


def training_block_summary(data: TrainingData) -> dict:
    confidence = data.train.confidence
    if confidence is None or len(confidence) != len(data.train.triples):
        raise ValueError("Block diagnostics require aligned training confidences")
    groups = loop_groups(data.train.triples)
    blocks = []
    for group in groups.unique(sorted=True).tolist():
        mask = groups == group
        blocks.append({
            "relation_id": group // 2,
            "self_loop": bool(group % 2),
            "triples": int(mask.sum().item()),
            "distinct_confidences": len(confidence[mask].unique()),
        })
    return {
        "nonempty_blocks": len(blocks),
        "singleton_blocks": sum(block["triples"] == 1 for block in blocks),
        "single_confidence_blocks": sum(block["distinct_confidences"] == 1 for block in blocks),
        "triples_in_single_confidence_blocks": sum(
            block["triples"] for block in blocks if block["distinct_confidences"] == 1
        ),
        "blocks": blocks,
    }


def distmult_source_unchanged(old_source: bytes, new_source: bytes) -> bool:
    def without_transe(source: bytes) -> str:
        tree = ast.parse(source.decode("utf-8"))
        tree.body = [
            node for node in tree.body
            if not isinstance(node, ast.ClassDef) or node.name != "TransEWithBias"
        ]
        return ast.dump(tree, include_attributes=False)

    return without_transe(old_source) == without_transe(new_source)


def matching_metadata(actual: object, expected: dict) -> bool:
    if not isinstance(actual, dict) or actual.keys() != expected.keys():
        return False
    for key, value in expected.items():
        if isinstance(value, float):
            candidate = actual[key]
            if not isinstance(candidate, float) or not math.isclose(
                candidate, value, rel_tol=1e-12, abs_tol=1e-15
            ):
                return False
        elif actual[key] != value:
            return False
    return True


def verify_stratified_permutation(
    data: TrainingData, result: dict, expected_seed: int
) -> torch.Tensor:
    confidence = data.train.confidence
    if confidence is None:
        raise ValueError("Stratified weighting requires training confidences")
    weights, mean = normalize_training_confidence(confidence, len(data.train.triples))
    groups = loop_groups(data.train.triples)
    indices = relation_permutation(groups, expected_seed)
    if not torch.equal(indices.sort().values, torch.arange(len(indices))):
        raise ValueError("Stratified permutation is not a bijection")
    if not torch.equal(groups[indices], groups):
        raise ValueError("Stratified permutation crosses relation/self-loop blocks")
    for group in groups.unique():
        mask = groups == group
        if not torch.equal(weights[indices][mask].sort().values, weights[mask].sort().values):
            raise ValueError(f"Stratified weight multiset changed in block {int(group)}")
        if not torch.equal(confidence[indices][mask].sort().values, confidence[mask].sort().values):
            raise ValueError(f"Stratified confidence multiset changed in block {int(group)}")
    expected = {
        "seed": expected_seed,
        "source_indices_sha256": hashlib.sha256(
            ",".join(map(str, indices.tolist())).encode("ascii")
        ).hexdigest(),
        "moved_indices": int((indices != torch.arange(len(indices))).sum().item()),
        "changed_confidences": int((confidence[indices] != confidence).sum().item()),
        "changed_weights": int((weights[indices] != weights).sum().item()),
        "grouping": "relation_and_self_loop",
    }
    if result["positive_weighting"]["permutation"] != expected:
        raise ValueError("Saved stratified permutation metadata differ from reconstruction")
    assert_close(mean, result["positive_weighting"]["train_mean_confidence"], "training mean")
    return indices


def read_new_pilot(
    directory: Path,
    data: TrainingData,
    variant: str,
    seed: int,
    permutation_seed: int | None = None,
    legacy_model_hash: str | None = None,
) -> tuple[dict, dict[str, torch.Tensor]]:
    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    model, weighting, objective = VARIANTS[variant]
    expected_config = asdict(
        BaselineConfig(
            model=model,
            device="cuda",
            epochs=20,
            seed=seed,
            weighting=weighting,
            permutation_seed=permutation_seed,
            objective=objective,
        )
    )
    if (
        result["status"] != "validation_only_pilot"
        or result["dataset"] != "cn15k"
        or result["model"] != model
        or result["config"] != expected_config
        or result["data_manifest_sha256"] != data.manifest_sha256
        or result["train_triples"] != len(data.train.triples)
        or result["validation_triples"] != len(data.validation.triples)
        or result["num_entities"] != data.num_entities
        or result["num_relations"] != data.num_relations
        or result["environment"]["device_backend"] != "rocm"
    ):
        raise ValueError(f"{directory}: unexpected pilot metadata")
    checkpoint_path = directory / "checkpoint.pt"
    if sha256(checkpoint_path) != result["checkpoint_sha256"]:
        raise ValueError(f"{directory}: checkpoint SHA-256 mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["config"] != expected_config or checkpoint["data_manifest_sha256"] != data.manifest_sha256:
        raise ValueError(f"{directory}: checkpoint metadata mismatch")
    state = checkpoint["model_state_dict"]
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError(f"{directory}: checkpoint has non-finite parameters")
    archive_path = directory / "source_snapshot.zip"
    if sha256(archive_path) != result["source_snapshot_sha256"]:
        raise ValueError(f"{directory}: source archive SHA-256 mismatch")
    with ZipFile(archive_path) as archive:
        if set(archive.namelist()) != set(SOURCES) or set(result["source_sha256"]) != set(SOURCES):
            raise ValueError(f"{directory}: unexpected source archive contents")
        for name in SOURCES:
            archived_source = archive.read(name)
            current_source = (ROOT / "src" / name).read_bytes()
            digest = hashlib.sha256(archived_source).hexdigest()
            if digest != result["source_sha256"][name]:
                raise ValueError(f"{directory}: archived source hash differs for {name}")
            if archived_source != current_source:
                compatible_legacy = (
                    name == "model.py"
                    and model == "distmult"
                    and legacy_model_hash is not None
                    and digest == legacy_model_hash
                    and distmult_source_unchanged(archived_source, current_source)
                )
                if not compatible_legacy:
                    raise ValueError(f"{directory}: source differs for {name}")
    confidence = validate_training_confidence(data.train.confidence, len(data.train.triples))
    if objective == "confidence_regression":
        expected_targets = {
            "train_mean_confidence": float(confidence.mean().item()),
            "min_confidence": float(confidence.min().item()),
            "max_confidence": float(confidence.max().item()),
        }
        if not matching_metadata(result["confidence_regression"], expected_targets):
            raise ValueError(f"{directory}: regression target metadata differ")
    elif result["confidence_regression"] is not None:
        raise ValueError(f"{directory}: unexpected regression metadata")
    saved_weighting = result["positive_weighting"]
    if saved_weighting["mode"] != weighting:
        raise ValueError(f"{directory}: saved weighting mode differs")
    if weighting == "uniform" and saved_weighting != {
        "mode": "uniform", "train_mean_confidence": None
    }:
        raise ValueError(f"{directory}: unexpected uniform weighting metadata")
    if weighting == "relation_loop_permuted":
        effective_seed = seed + 300_000 if permutation_seed is None else permutation_seed
        verify_stratified_permutation(data, result, effective_seed)
    if weighting in {"confidence", "relation_loop_permuted"}:
        weights, mean = normalize_training_confidence(confidence, len(data.train.triples))
        expected_weighting: dict[str, object] = {
            "mode": weighting,
            "train_mean_confidence": mean,
            "min_weight": float(weights.min().item()),
            "max_weight": float(weights.max().item()),
        }
        if weighting == "relation_loop_permuted":
            expected_weighting["permutation"] = saved_weighting["permutation"]
        if not matching_metadata(saved_weighting, expected_weighting):
            raise ValueError(f"{directory}: confidence weighting metadata differ")
    return result, state


def normalized_config(config: dict) -> dict:
    return {"objective": "classification", "permutation_seed": None, **config}


def validate_history(result: dict, label: str) -> None:
    history = result["history"]
    if [row["epoch"] for row in history] != list(range(21)):
        raise ValueError(f"{label}: expected epochs 0 through 20")
    initial = history[0]["validation"]["confidence_ranking"]["distinct_confidence_ndcg_at_10"]
    if not math.isfinite(initial) or initial != history[0]["selection_metric"]:
        raise ValueError(f"{label}: invalid initial selection metric")
    for row in history[1:]:
        if not math.isfinite(row["train_loss"]):
            raise ValueError(f"{label}: non-finite training loss")
    validations = [row for row in history if row["epoch"] > 0 and "selection_metric" in row]
    if [row["epoch"] for row in validations] != [5, 10, 15, 20]:
        raise ValueError(f"{label}: unexpected validation epochs")
    for row in validations:
        metric = row["validation"]["confidence_ranking"]["distinct_confidence_ndcg_at_10"]
        if not math.isfinite(metric) or metric != row["selection_metric"]:
            raise ValueError(f"{label}: invalid selection metric")
    best = max(validations, key=lambda row: row["selection_metric"])
    if result["best_epoch"] != best["epoch"] or result["best_validation_metric"] != best["selection_metric"]:
        raise ValueError(f"{label}: chosen checkpoint does not match the first best validation")


def positive_confidence_errors(model: BaselineModel, data: TrainingData) -> dict:
    confidence = data.validation.confidence
    training_confidence = data.train.confidence
    if confidence is None or training_confidence is None or len(confidence) != len(data.validation.triples):
        raise ValueError("Confidence-error diagnostics require aligned training and validation labels")
    model.eval()
    with torch.no_grad():
        logits = torch.cat([
            model.score_hrt(batch).reshape(-1)
            for batch in data.validation.triples.split(1024)
        ])
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite validation logits")
    predictions = torch.sigmoid(logits).double()
    actual = confidence.double()
    training_mean = float(training_confidence.double().mean().item())
    difference = predictions - actual
    baseline = training_mean - actual
    return {
        "positive_validation_triples": len(actual),
        "prediction_mean": float(predictions.mean().item()),
        "prediction_min": float(predictions.min().item()),
        "prediction_max": float(predictions.max().item()),
        "validation_target_mean": float(actual.mean().item()),
        "raw_sigmoid_mse": float(difference.square().mean().item()),
        "raw_sigmoid_mae": float(difference.abs().mean().item()),
        "training_mean_constant": training_mean,
        "constant_mse": float(baseline.square().mean().item()),
        "constant_mae": float(baseline.abs().mean().item()),
    }


def evaluate_pilot(
    result: dict, state: dict[str, torch.Tensor], data: TrainingData, factory: CoreTriplesFactory
) -> tuple[dict, dict]:
    config = result["config"]
    model = create_baseline_model(config["model"], factory, config["embedding_dim"], config["seed"])
    model.load_state_dict(state)
    values = query_ndcg(model, data)
    all_values = [value for value, _ in values.values()]
    distinct = [value for value, is_distinct in values.values() if is_distinct]
    if not all_values or not distinct:
        raise ValueError("No validation queries or no distinct-confidence queries")
    reproduced = {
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
    for metric, actual in reproduced.items():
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
    return values, {
        "edge_strata": {name: subgroup_metrics(groups[name], ranks) for name in STRATA},
        "positive_confidence_error": positive_confidence_errors(model, data),
    }


def replay_comparison(
    original: dict, original_state: dict[str, torch.Tensor],
    repeat: dict, repeat_state: dict[str, torch.Tensor],
) -> dict:
    if normalized_config(original["config"]) != normalized_config(repeat["config"]):
        raise ValueError("Replay configuration differs")
    if original["config"]["weighting"] == "relation_loop_permuted" and (
        original["positive_weighting"]["permutation"] != repeat["positive_weighting"]["permutation"]
    ):
        raise ValueError("Replay permutations differ")
    if original_state.keys() != repeat_state.keys():
        raise ValueError("Replay checkpoint tensor names differ")
    max_difference = max(
        float((original_state[key] - repeat_state[key]).abs().max().item()) for key in original_state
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


def held_out_negative_overlap(data: TrainingData, seed: int) -> dict:
    if not len(data.validation.triples):
        raise ValueError("Selection-positive overlap requires a nonempty validation split")
    sampler = FilteredNegativeSampler(data.train.triples, data.num_entities, data.num_relations)
    shuffle_rng = torch.Generator().manual_seed(seed + 100_000)
    negative_rng = torch.Generator().manual_seed(seed + 200_000)
    order = torch.randperm(len(data.train.triples), generator=shuffle_rng)
    known_selection = torch.sort(
        _encode(data.validation.triples, data.num_entities, data.num_relations)
    ).values
    matches = []
    sample_count = 0
    for indices in order.split(1024):
        negatives = sampler.sample(data.train.triples[indices], 5, negative_rng).reshape(-1, 3)
        codes = _encode(negatives, data.num_entities, data.num_relations)
        positions = torch.searchsorted(known_selection, codes)
        overlap = (positions < len(known_selection)) & (
            known_selection[positions.clamp(max=len(known_selection) - 1)] == codes
        )
        matches.append(codes[overlap])
        sample_count += len(codes)
    found = torch.cat(matches)
    return {
        "seed": seed,
        "epoch": 1,
        "sampled_negative_occurrences": sample_count,
        "matching_selection_positive_occurrences": len(found),
        "distinct_matching_selection_triples": len(found.unique()),
        "matching_occurrence_fraction": len(found) / sample_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "week09_validation_analysis.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = load_training_data(DATA_DIR)
    factory = CoreTriplesFactory(
        mapped_triples=data.train.triples,
        num_entities=data.num_entities,
        num_relations=data.num_relations,
        create_inverse_triples=False,
    )
    runs, states, directories = {}, {}, {}
    for seed in (42, 43, 44):
        for variant, (_, weighting, _) in VARIANTS.items():
            key = f"{variant}_{seed}"
            if variant in {"d0", "d1", "d2"}:
                directory = directory_for(seed, weighting)
                result, state = read_pilot(directory, data, seed, weighting)
            else:
                directory = new_directory(variant, seed)
                result, state = read_new_pilot(directory, data, variant, seed)
            validate_history(result, key)
            runs[key], states[key], directories[key] = result, state, directory
        for pair in (("d0", "d1"), ("d0", "d2"), ("d0", "d2s"), ("d0", "d3"), ("t0", "t1")):
            first, second = (runs[f"{variant}_{seed}"] for variant in pair)
            exclude = {"weighting", "objective", "permutation_seed"}
            first_config = {k: v for k, v in normalized_config(first["config"]).items() if k not in exclude}
            second_config = {k: v for k, v in normalized_config(second["config"]).items() if k not in exclude}
            if first_config != second_config or first["history"][0] != second["history"][0]:
                raise ValueError(f"Seed {seed}: {pair} are not paired at initialization")

    extras = {
        "d1_42_compatibility": ("d1", "week09_cn15k_distmult_confidence_gpu_seed42_e20_compatibility_v2", None),
        "d3_42_repeat": ("d3", "week09_cn15k_distmult_confidence_regression_gpu_seed42_e20_repeat_v2", None),
        "d2s_42_repeat": ("d2s", "week09_cn15k_distmult_relation_loop_permuted_gpu_seed42_e20_repeat_v2", None),
        "t1_42_repeat": ("t1", "week09_cn15k_transe_confidence_gpu_seed42_e20_repeat_v2", None),
        "d2s_42_perm400042": ("d2s", "week09_cn15k_distmult_relation_loop_permuted_gpu_seed42_perm400042_e20_v2", 400042),
        "d2s_42_perm500042": ("d2s", "week09_cn15k_distmult_relation_loop_permuted_gpu_seed42_perm500042_e20_v2", 500042),
    }
    for key, (variant, name, permutation_seed) in extras.items():
        directory = ROOT / "results" / name
        runs[key], states[key] = read_new_pilot(directory, data, variant, 42, permutation_seed)
        directories[key] = directory
        validate_history(runs[key], key)

    benchmark_path = ROOT / "results" / "week09_transe_scoring_benchmark.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    if benchmark["analysis_source_sha256"] != sha256(ROOT / "research" / "week09_transe_scoring_benchmark.py"):
        raise ValueError("Original benchmark source hash mismatch")
    legacy_model_hash = benchmark["optimized_model_sha256"]
    preliminary = {
        "pre_fix_d1_42": ("d1", 42, "week09_cn15k_distmult_confidence_gpu_seed42_e20_compatibility"),
        "pre_fix_d3_42": ("d3", 42, "week09_cn15k_distmult_confidence_regression_gpu_seed42_e20"),
        "pre_fix_d3_43": ("d3", 43, "week09_cn15k_distmult_confidence_regression_gpu_seed43_e20"),
        "pre_fix_d3_44": ("d3", 44, "week09_cn15k_distmult_confidence_regression_gpu_seed44_e20"),
        "pre_fix_d3_42_repeat": ("d3", 42, "week09_cn15k_distmult_confidence_regression_gpu_seed42_e20_repeat"),
    }
    for key, (variant, seed, name) in preliminary.items():
        directory = ROOT / "results" / name
        runs[key], states[key] = read_new_pilot(
            directory, data, variant, seed, legacy_model_hash=legacy_model_hash
        )
        directories[key] = directory
        validate_history(runs[key], key)

    analyses, query_values = {}, {}
    for key in runs:
        result = runs[key]
        analyses[key] = summarize_pilot(directories[key], result)
        analyses[key]["objective"] = result["config"].get("objective", "classification")
        query_values[key], details = evaluate_pilot(result, states[key], data, factory)
        analyses[key].update(details)
        print(f"Verified {key}: checkpoint, selection, filtered ranking, and strata", flush=True)

    comparisons = {}
    curves = {}
    for seed in (42, 43, 44):
        comparisons[str(seed)] = {}
        for left, right in (("d1", "d3"), ("t1", "t0"), ("d1", "d2s")):
            comparison = paired_query_bootstrap(
                query_values[f"{right}_{seed}"], query_values[f"{left}_{seed}"],
                resamples=2000, seed=90_000 + seed,
            )
            comparison["mean_difference"] = comparison.pop("mean_d1_minus_d0")
            comparisons[str(seed)][f"{left}_minus_{right}"] = comparison
        curves[str(seed)] = [
            {
                "epoch": epoch,
                **{
                    variant: next(
                        row["selection_metric"] for row in runs[f"{variant}_{seed}"]["history"]
                        if row["epoch"] == epoch
                    )
                    for variant in VARIANTS
                },
            }
            for epoch in (5, 10, 15, 20)
        ]

    structures = {"d1_original": training_structure(data)}
    for permutation_seed in (300042, 300043, 300044, 400042, 500042):
        indices = relation_permutation(loop_groups(data.train.triples), permutation_seed)
        structures[f"d2s_{permutation_seed}"] = training_structure(data, indices)
    for permutation_seed in (300042, 300043, 300044):
        indices = relation_permutation(data.train.triples[:, 1], permutation_seed)
        structures[f"d2_{permutation_seed}"] = training_structure(data, indices)

    replays = {
        variant: replay_comparison(
            runs[f"{variant}_42"], states[f"{variant}_42"], runs[extra], states[extra]
        )
        for variant, extra in (
            ("d1", "d1_42_compatibility"),
            ("d3", "d3_42_repeat"),
            ("d2s", "d2s_42_repeat"),
            ("t1", "t1_42_repeat"),
        )
    }
    for before, after in (
        ("pre_fix_d1_42", "d1_42_compatibility"),
        ("pre_fix_d3_42", "d3_42"),
        ("pre_fix_d3_43", "d3_43"),
        ("pre_fix_d3_44", "d3_44"),
        ("pre_fix_d3_42_repeat", "d3_42_repeat"),
    ):
        replays[f"{before}_vs_corrected"] = replay_comparison(
            runs[before], states[before], runs[after], states[after]
        )
    negative_overlap = {str(seed): held_out_negative_overlap(data, seed) for seed in (42, 43, 44)}
    output = {
        "status": "exploratory_validation_selection_only",
        "data_manifest_sha256": data.manifest_sha256,
        "analysis_source_sha256": sha256(Path(__file__)),
        "shared_diagnostic_source_sha256": sha256(ROOT / "research" / "week04_07_validation_diagnostics.py"),
        "week08_helper_source_sha256": sha256(ROOT / "research" / "week08_validation_analysis.py"),
        "pre_fix_benchmark_sha256": sha256(benchmark_path),
        "pre_fix_model_sha256": legacy_model_hash,
        "evaluation_source_sha256": {name: sha256(ROOT / "src" / name) for name in SOURCES},
        "environment": {
            "torch": str(torch.__version__),
            "pykeen": importlib.metadata.version("pykeen"),
            "device": "cpu",
            "threads": 4,
        },
        "runs": analyses,
        "paired_distinct_query_bootstrap": comparisons,
        "epoch_matched_selection_ndcg": curves,
        "training_relation_loop_blocks": training_block_summary(data),
        "training_confidence_structure": structures,
        "replays": replays,
        "first_epoch_selection_positive_negative_overlap": negative_overlap,
        "limitations": [
            "Validation also selected checkpoints; bootstrap conditions on selected checkpoints.",
            "Graph queries may be dependent; the bootstrap does not prove a test-set effect.",
            "D2S preserves relation/self-loop multisets, not all structural associations.",
            "Few shuffled controls are not a formal permutation test.",
            "Subgroup ranks filter against train plus all validation-selection positives.",
            "Raw sigmoid confidence errors describe observed positives, not probability calibration.",
            "Overlap counts only annotated selection triples; uncertain annotations do not certify false negatives.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(output, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Saved validation-only analysis to {args.output}", flush=True)


if __name__ == "__main__":
    main()
