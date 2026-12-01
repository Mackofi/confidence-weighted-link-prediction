"""Verify the pre-registered seed-42 learning-rate selection runs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import torch
from pykeen.triples import CoreTriplesFactory

from src.metrics import confidence_ranking, filtered_ranking
from src.model import create_baseline_model
from src.processed import TrainingData, load_training_data
from src.train_distmult import BaselineConfig, _read_training_sources


ROOT = Path(__file__).resolve().parent.parent
DATASETS = {
    "cn15k": "8fd130617fc2f68e9a2645e66f6ff6f564f3091798c1895bfffd2964d52177bb",
    "fb15k237": "f6852463505725f2b41a419151be1c809a4fc8bb33e335739927bb962746f875",
}
SOURCE_HASHES = {
    "train_distmult.py": "03ea13c041622f4157bb0f169aab8113edf6dff835420f19124335046b8977cb",
    "model.py": "0b2053346cf08e9fb93be7876f3ba13937fc25dbe4ca018e52742c587ee5a124",
    "metrics.py": "5e62c89b6cd8ff410d064697e1c12c034e66a63dbac0891434746f5cc794cc13",
    "processed.py": "fd732a7eca04a82879542e560dce3a55322050fca6d8ad84c8a0c7bc37918f32",
}
PREREGISTRATION_SHA256 = "5675bbf7ce03bed17d08728af0e3f2f7c98d9f7dab9f8d50e5e27d02db809a4d"
LEARNING_RATES = (0.001, 0.003)
DATA_MODELS = (
    ("cn15k", "distmult"),
    ("cn15k", "transe"),
    ("fb15k237", "distmult"),
    ("fb15k237", "transe"),
)


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def run_name(dataset: str, model: str, learning_rate: float) -> str:
    label = "lr1e-3" if learning_rate == 0.001 else "lr3e-3"
    return f"week10_lr_select_{dataset}_{model}_{label}_seed42_e100"


def assert_close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError(f"{label} differs: recomputed {actual} != saved {expected}")


def selection_metric(result: dict) -> tuple[str, float, int]:
    dataset = result["dataset"]
    epoch = result["best_epoch"]
    if dataset == "cn15k":
        name = "distinct_confidence_ndcg_at_10"
        row = next(item for item in result["history"] if item["epoch"] == epoch)
        metrics = row["validation"]["confidence_ranking"]
        return name, metrics[name], metrics["distinct_confidence_queries"]
    if dataset == "fb15k237":
        name = "filtered_validation_mrr"
        ranking = result["filtered_validation_ranking"]["both"]
        return name, ranking["mrr"], ranking["triples"]
    raise ValueError(f"Unexpected dataset: {dataset}")


def load_and_verify_run(dataset: str, model: str, learning_rate: float, data: TrainingData) -> tuple[dict, dict, Path]:
    directory = ROOT / "results" / run_name(dataset, model, learning_rate)
    result_path = directory / "result.json"
    checkpoint_path = directory / "checkpoint.pt"
    archive_path = directory / "source_snapshot.zip"
    if not all(path.is_file() for path in (result_path, checkpoint_path, archive_path)):
        raise FileNotFoundError(f"{directory}: expected result, checkpoint, and source archive")

    result = json.loads(result_path.read_text(encoding="utf-8"))
    expected_config = asdict(
        BaselineConfig(
            model=model,
            device="cuda",
            learning_rate=learning_rate,
            epochs=100,
            seed=42,
            weighting="uniform",
        )
    )
    if (
        result["status"] != "validation_only_pilot"
        or result["dataset"] != dataset
        or result["model"] != model
        or result["config"] != expected_config
        or result["data_manifest_sha256"] != data.manifest_sha256
        or result["train_triples"] != len(data.train.triples)
        or result["validation_triples"] != len(data.validation.triples)
        or result["num_entities"] != data.num_entities
        or result["num_relations"] != data.num_relations
        or result["environment"]["device"] != "cuda"
        or result["environment"]["device_backend"] != "rocm"
        or not result["environment"]["device_name"]
    ):
        raise ValueError(f"{directory}: unexpected run metadata")

    if sha256_file(checkpoint_path) != result["checkpoint_sha256"]:
        raise ValueError(f"{directory}: checkpoint SHA-256 mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        checkpoint["config"] != expected_config
        or checkpoint["data_manifest_sha256"] != data.manifest_sha256
        or any(not torch.isfinite(value).all() for value in checkpoint["model_state_dict"].values())
    ):
        raise ValueError(f"{directory}: checkpoint metadata or tensor validation failed")

    if sha256_file(archive_path) != result["source_snapshot_sha256"]:
        raise ValueError(f"{directory}: source archive SHA-256 mismatch")
    with ZipFile(archive_path) as archive:
        if set(archive.namelist()) != set(SOURCE_HASHES):
            raise ValueError(f"{directory}: unexpected source archive members")
        if set(result["source_sha256"]) != set(SOURCE_HASHES):
            raise ValueError(f"{directory}: unexpected source hash entries")
        for filename, expected_hash in SOURCE_HASHES.items():
            archived = archive.read(filename)
            if sha256_bytes(archived) != expected_hash or result["source_sha256"][filename] != expected_hash:
                raise ValueError(f"{directory}: incorrect archived source hash for {filename}")
            if archived != _read_training_sources()[filename]:
                raise ValueError(f"{directory}: archived {filename} differs from current source")

    history = result["history"]
    if not history or [row["epoch"] for row in history] != list(range(len(history))):
        raise ValueError(f"{directory}: training history is incomplete or non-contiguous")
    max_epoch = history[-1]["epoch"]
    if max_epoch > 100 or not 5 <= max_epoch <= 100:
        raise ValueError(f"{directory}: unexpected stopping epoch {max_epoch}")
    validations = [row for row in history if "selection_metric" in row]
    if [row["epoch"] for row in validations] != [0, *range(5, max_epoch + 1, 5)]:
        raise ValueError(f"{directory}: unexpected validation schedule")
    for row in history[1:]:
        if not math.isfinite(row["train_loss"]):
            raise ValueError(f"{directory}: non-finite training loss")
    candidates = [row for row in validations if row["epoch"] > 0]
    best = max(candidates, key=lambda row: row["selection_metric"])
    if (
        best["epoch"] != result["best_epoch"]
        or best["selection_metric"] != result["best_validation_metric"]
        or result["selection_metric_name"]
        != ("distinct_confidence_ndcg_at_10" if dataset == "cn15k" else "filtered_validation_mrr")
    ):
        raise ValueError(f"{directory}: saved checkpoint does not match the first best validation")

    factory = CoreTriplesFactory(
        mapped_triples=data.train.triples,
        num_entities=data.num_entities,
        num_relations=data.num_relations,
        create_inverse_triples=False,
    )
    fitted_model = create_baseline_model(model, factory, expected_config["embedding_dim"], 42)
    fitted_model.load_state_dict(checkpoint["model_state_dict"])
    fitted_model.eval()
    if dataset == "cn15k":
        confidence = data.validation.confidence
        if confidence is None:
            raise ValueError("CN15K validation confidence is missing")
        recomputed = confidence_ranking(
            fitted_model, data.train.triples, data.validation.triples, confidence
        )
        stored = next(row["validation"]["confidence_ranking"] for row in history if row["epoch"] == best["epoch"])
        if recomputed.keys() != stored.keys():
            raise ValueError(f"{directory}: validation nDCG fields differ")
        for key in recomputed:
            assert_close(recomputed[key], stored[key], f"{directory} {key}")
        if recomputed["distinct_confidence_queries"] != 783:
            raise ValueError(f"{directory}: unexpected primary query count")
    else:
        recomputed = filtered_ranking(fitted_model, data.train.triples, data.validation.triples)
        stored = result["filtered_validation_ranking"]
        for side in ("head", "tail", "both"):
            for metric, value in recomputed[side].items():
                if isinstance(value, float):
                    assert_close(value, stored[side][metric], f"{directory} {side} {metric}")
                elif value != stored[side][metric]:
                    raise ValueError(f"{directory}: {side} {metric} count differs")
        if recomputed["both"]["triples"] != 17_526 or recomputed["both"]["ranks"] != 35_052:
            raise ValueError(f"{directory}: unexpected FB15k-237 validation denominator")

    metric_name, metric_value, queries = selection_metric(result)
    if metric_name == "distinct_confidence_ndcg_at_10":
        assert_close(metric_value, recomputed[metric_name], f"{directory} primary selection metric")
    else:
        assert_close(metric_value, recomputed["both"]["mrr"], f"{directory} primary selection metric")
    summary = {
        "result_path": str(result_path.relative_to(ROOT)),
        "result_sha256": sha256_file(result_path),
        "checkpoint_sha256": result["checkpoint_sha256"],
        "source_snapshot_sha256": result["source_snapshot_sha256"],
        "dataset_manifest_sha256": result["data_manifest_sha256"],
        "config": expected_config,
        "environment": {
            "device": result["environment"]["device"],
            "backend": result["environment"]["device_backend"],
            "device_name": result["environment"]["device_name"],
            "torch": result["environment"]["torch"],
            "hip": result["environment"]["hip"],
            "pykeen": result["environment"]["pykeen"],
            "python": result["environment"]["python"].splitlines()[0],
        },
        "best_epoch": result["best_epoch"],
        "stopping_epoch": max_epoch,
        "selection_metric_name": metric_name,
        "selection_metric": metric_value,
        "selection_queries": queries,
        "elapsed_seconds": result["elapsed_seconds"],
        "peak_gpu_allocated_bytes": result["peak_gpu_allocated_bytes"],
        "validation_metrics": recomputed,
        "history": history,
    }
    return result, checkpoint["model_state_dict"], summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "week10_learning_rate_selection.json"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = {}
    for dataset, expected_hash in DATASETS.items():
        dataset_dir = ROOT / "data" / "processed" / dataset
        if sha256_file(dataset_dir / "manifest.json") != expected_hash:
            raise ValueError(f"{dataset}: processed-data manifest changed after preregistration")
        data[dataset] = load_training_data(dataset_dir)
    preregistration = ROOT / "research" / "week10_preregistration.md"
    if sha256_file(preregistration) != PREREGISTRATION_SHA256:
        raise ValueError("The frozen week-ten preregistration has changed")

    runs = {}
    states = {}
    for dataset, model in DATA_MODELS:
        for learning_rate in LEARNING_RATES:
            key = f"{dataset}_{model}_{learning_rate:.3f}"
            result, state, summary = load_and_verify_run(dataset, model, learning_rate, data[dataset])
            runs[key], states[key] = result, state
            summary["run_id"] = key
            print(
                f"Verified {key}: best_epoch={summary['best_epoch']}, "
                f"{summary['selection_metric_name']}={summary['selection_metric']:.8f}",
                flush=True,
            )
            runs[key]["_verified_summary"] = summary

    comparisons = {}
    selections = {}
    for dataset, model in DATA_MODELS:
        low_key = f"{dataset}_{model}_0.001"
        high_key = f"{dataset}_{model}_0.003"
        low, high = runs[low_key], runs[high_key]
        if low["history"][0] != high["history"][0]:
            raise ValueError(f"{dataset}/{model}: initial validation states differ")
        if low["config"] | {"learning_rate": 0.003} != high["config"]:
            raise ValueError(f"{dataset}/{model}: candidates differ beyond the registered rate")
        low_state, high_state = states[low_key], states[high_key]
        if low_state.keys() != high_state.keys():
            raise ValueError(f"{dataset}/{model}: checkpoint tensor names differ")
        epochs = sorted(
            {row["epoch"] for row in low["history"] if "selection_metric" in row}
            & {row["epoch"] for row in high["history"] if "selection_metric" in row}
        )
        low_curve = {row["epoch"]: row["selection_metric"] for row in low["history"] if "selection_metric" in row}
        high_curve = {row["epoch"]: row["selection_metric"] for row in high["history"] if "selection_metric" in row}
        metric_name, low_metric, _ = selection_metric(low)
        high_name, high_metric, _ = selection_metric(high)
        if high_name != metric_name:
            raise ValueError("Paired candidates use different selection metrics")
        winner = 0.001 if low_metric >= high_metric else 0.003
        comparisons[f"{dataset}_{model}"] = {
            "selection_metric_name": metric_name,
            "learning_rate_0.001": low_metric,
            "learning_rate_0.003": high_metric,
            "difference_0.003_minus_0.001": high_metric - low_metric,
            "selection_units": selection_metric(low)[2],
            "common_validation_epochs": [
                {
                    "epoch": epoch,
                    "lr_0.001": low_curve[epoch],
                    "lr_0.003": high_curve[epoch],
                    "difference_0.003_minus_0.001": high_curve[epoch] - low_curve[epoch],
                }
                for epoch in epochs
            ],
            "identical_epoch_zero_validation": True,
            "checkpoint_states_identical": all(
                torch.equal(low_state[key], high_state[key]) for key in low_state
            ),
        }
        selections[f"{dataset}_{model}"] = {
            "learning_rate": winner,
            "selection_metric_name": metric_name,
            "selection_metric": max(low_metric, high_metric),
            "tie_rule": "lower learning rate wins",
            "selected_run_id": high_key if winner == 0.003 else low_key,
        }

    output = {
        "status": "preregistered_validation_only_learning_rate_selection",
        "preregistration_sha256": PREREGISTRATION_SHA256,
        "analysis_source_sha256": sha256_file(Path(__file__)),
        "data_manifest_sha256": {name: data[name].manifest_sha256 for name in DATASETS},
        "environment": {
            "torch": str(torch.__version__),
            "pykeen": importlib.metadata.version("pykeen"),
            "device": "cpu",
            "threads": 4,
        },
        "selection_rule": (
            "Choose the rate with the larger pre-registered validation metric; "
            "on an exact tie choose 0.001."
        ),
        "runs": {
            key: value["_verified_summary"]
            for key, value in runs.items()
        },
        "paired_comparisons": comparisons,
        "selected_learning_rates": selections,
        "limitations": [
            "The same validation split selected the learning rate and checkpoint; selected values are not independent performance estimates.",
            "Only two pre-registered learning rates and the seed-42 uniform baselines were evaluated.",
            "The results do not characterize all hyperparameters, training seeds, or weighted variants.",
            "No calibration or test labels were loaded or evaluated.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(output, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Saved week-ten learning-rate analysis to {args.output}", flush=True)


if __name__ == "__main__":
    main()
