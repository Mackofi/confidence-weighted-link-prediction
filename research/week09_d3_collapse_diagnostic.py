"""Reproduce the seed-42 D3 trajectory and retain its final epoch for diagnosis."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from pykeen.triples import CoreTriplesFactory

from research.week04_07_validation_diagnostics import DATA_DIR, ROOT, sha256
from research.week09_validation_analysis import (
    new_directory,
    positive_confidence_errors,
    read_new_pilot,
)
from src.model import BaselineModel, create_baseline_model
from src.processed import TrainingData, load_training_data
from src.train_distmult import BaselineConfig, _read_training_sources, fit_baseline


def constant_regression_baseline(confidence: torch.Tensor) -> dict:
    if confidence.ndim != 1 or not confidence.numel():
        raise ValueError("Constant baseline requires a nonempty confidence vector")
    confidence = confidence.double()
    if not torch.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any():
        raise ValueError("Constant baseline requires finite confidence in [0, 1]")
    mean = float(confidence.mean().item())
    prediction = mean / 2
    loss = float(((confidence - prediction).square().mean() + prediction**2).item())
    return {
        "training_mean_confidence": mean,
        "constant_prediction": prediction,
        "unregularized_constant_loss": loss,
    }


def model_diagnostics(model: BaselineModel, data: TrainingData) -> dict:
    confidence = data.train.confidence
    if confidence is None or len(confidence) != len(data.train.triples):
        raise ValueError("Model diagnostics require aligned training confidences")
    model.eval()
    with torch.no_grad():
        entities = model.entity_representations[0](indices=None)
        relations = model.relation_representations[0](indices=None)
        if not torch.isfinite(entities).all() or not torch.isfinite(relations).all():
            raise ValueError("Non-finite embedding parameters")
        entity_abs_max = float(entities.abs().max().item())
        relation_abs_max = float(relations.abs().max().item())
        entity_norm_max = float(torch.linalg.vector_norm(entities, dim=-1).max().item())
        relation_norm_max = float(torch.linalg.vector_norm(relations, dim=-1).max().item())
        logits = torch.cat([
            model.score_hrt(batch).reshape(-1) for batch in data.train.triples.split(1024)
        ])
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite training logits")
        prediction = torch.sigmoid(logits).double()
        queries = sorted({(int(head), int(relation)) for head, relation, _ in data.validation.triples.tolist()})
        if not queries:
            raise ValueError("Model diagnostics require selection queries")
        spans = []
        for batch in torch.tensor(queries, dtype=torch.long).split(128):
            scores = model.score_t(batch, slice_size=1024)
            spans.append((scores.max(dim=1).values - scores.min(dim=1).values).double())
        spans = torch.cat(spans)
        bias = float(model.bias.item())
    dimension = entities.shape[-1]
    return {
        "bias": bias,
        "sigmoid_bias": float(torch.sigmoid(torch.tensor(bias, dtype=torch.float64)).item()),
        "maximum_absolute_entity_component": entity_abs_max,
        "maximum_absolute_relation_component": relation_abs_max,
        "maximum_entity_l2_norm": entity_norm_max,
        "maximum_relation_l2_norm": relation_norm_max,
        "all_triples_real_arithmetic_product_bound": dimension * entity_abs_max**2 * relation_abs_max,
        "training_positive_prediction_min": float(prediction.min().item()),
        "training_positive_prediction_max": float(prediction.max().item()),
        "training_positive_prediction_mean": float(prediction.mean().item()),
        "training_positive_mse": float((prediction - confidence.double()).square().mean().item()),
        "selection_queries": len(spans),
        "selection_queries_all_candidates_exactly_tied": int((spans == 0).sum().item()),
        "selection_candidate_score_span_median": float(spans.median().item()),
        "selection_candidate_score_span_max": float(spans.max().item()),
        "selection_positive_confidence_error": positive_confidence_errors(model, data),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "week09_cn15k_distmult_d3_epoch20_diagnostic",
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    data = load_training_data(DATA_DIR)
    original_directory = new_directory("d3", 42)
    original, original_state = read_new_pilot(original_directory, data, "d3", 42)
    config = BaselineConfig(
        model="distmult",
        device="cuda",
        objective="confidence_regression",
        epochs=20,
        validation_interval=20,
        seed=42,
    )
    expected_original = {**asdict(config), "validation_interval": 5}
    if original["config"] != expected_original:
        raise ValueError("Original run differs from the intended paired diagnostic configuration")
    result, final_state = fit_baseline(data, config)
    if result["best_epoch"] != 20:
        raise RuntimeError("The diagnostic did not retain the final epoch")
    original_losses = [row["train_loss"] for row in original["history"] if row["epoch"] > 0]
    repeated_losses = [row["train_loss"] for row in result["history"] if row["epoch"] > 0]
    if len(original_losses) != 20 or len(repeated_losses) != 20:
        raise ValueError("Expected complete twenty-epoch training trajectories")
    loss_delta = max(abs(a - b) for a, b in zip(original_losses, repeated_losses, strict=True))
    original_epoch20 = next(row["selection_metric"] for row in original["history"] if row["epoch"] == 20)
    repeated_epoch20 = result["best_validation_metric"]

    factory = CoreTriplesFactory(
        mapped_triples=data.train.triples,
        num_entities=data.num_entities,
        num_relations=data.num_relations,
        create_inverse_triples=False,
    )
    model = create_baseline_model("distmult", factory, config.embedding_dim, config.seed)
    model.load_state_dict(original_state)
    selected_summary = model_diagnostics(model, data)
    model.load_state_dict(final_state)
    final_summary = model_diagnostics(model, data)
    training_confidence = data.train.confidence
    if training_confidence is None:
        raise ValueError("D3 diagnostics require training confidence")
    diagnostics = {
        "original_result_sha256": sha256(original_directory / "result.json"),
        "original_checkpoint_sha256": original["checkpoint_sha256"],
        "original_selected_epoch": original["best_epoch"],
        "original_epoch20_selection_metric": original_epoch20,
        "rerun_epoch20_selection_metric": repeated_epoch20,
        "identical_epoch_training_losses": original_losses == repeated_losses,
        "maximum_absolute_epoch_loss_difference": loss_delta,
        "identical_epoch20_selection_metric": original_epoch20 == repeated_epoch20,
        "constant_baseline": constant_regression_baseline(training_confidence),
        "original_selected_checkpoint": selected_summary,
        "rerun_epoch20_checkpoint": final_summary,
        "analysis_source_sha256": sha256(Path(__file__)),
        "shared_analysis_source_sha256": sha256(ROOT / "research" / "week09_validation_analysis.py"),
        "limitations": [
            "The epoch-20 checkpoint is from a paired rerun, not the original selected checkpoint.",
            "The constant optimum omits optimizer weight decay and assumes one common prediction.",
            "The product bound is a real-arithmetic bound; actual float32 rounding may differ.",
            "The diagnostic uses training and selection data only and is not hyperparameter tuning.",
        ],
    }
    if not math.isfinite(loss_delta):
        raise RuntimeError("Non-finite trajectory difference")
    sources = _read_training_sources()
    if {name: hashlib.sha256(content).hexdigest() for name, content in sources.items()} != result["source_sha256"]:
        raise RuntimeError("Training sources changed before saving the diagnostic")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    archive_path = args.output_dir / "source_snapshot.zip"
    with archive_path.open("xb") as file, ZipFile(file, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in sources.items():
            archive.writestr(name, content)
    checkpoint_path = args.output_dir / "checkpoint.pt"
    with checkpoint_path.open("xb") as file:
        torch.save(
            {
                "model_state_dict": final_state,
                "config": asdict(config),
                "data_manifest_sha256": data.manifest_sha256,
            },
            file,
        )
    result["source_snapshot_sha256"] = sha256(archive_path)
    result["checkpoint_sha256"] = sha256(checkpoint_path)
    result["posthoc_collapse_diagnostic"] = diagnostics
    with (args.output_dir / "result.json").open("x", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Saved post-hoc diagnostic to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
