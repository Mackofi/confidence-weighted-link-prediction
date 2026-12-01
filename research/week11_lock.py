"""Verify all selected checkpoints and freeze the final evaluation inputs."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import torch
from pykeen.triples import CoreTriplesFactory

from research.week10_lr_selection import assert_close
from research.week11_train import (
    PLAN_SHA256, RATES, ROOT, SEEDS, SOURCE_HASHES, VARIANTS, WEEK10_SHA256,
    digest, run_dir, verify_inputs,
)
from src.metrics import confidence_ranking, filtered_ranking
from src.model import create_baseline_model
from src.processed import load_training_data
from src.train_distmult import BaselineConfig, normalize_training_confidence, relation_permutation


LOCK = ROOT / "results" / "week11_locked_checkpoints.json"
EVALUATOR = ROOT / "research" / "week11_final_evaluation.py"
TESTS = ROOT / "tests" / "test_week11_evaluation.py"


def all_runs() -> list[tuple[str, str, int]]:
    return [
        ("cn15k", variant, seed) for variant in VARIANTS for seed in SEEDS
    ] + [
        ("fb15k237", variant, seed) for variant in ("d0", "t0") for seed in SEEDS
    ]


def directory(dataset: str, variant: str, seed: int, selection: dict) -> Path:
    model = VARIANTS[variant][0]
    if seed == 42 and variant in {"d0", "t0"}:
        key = f"{dataset}_{model}_{RATES[(dataset, model)]:.3f}"
        path = ROOT / selection["runs"][key]["result_path"]
        if digest(path) != selection["runs"][key]["result_sha256"]:
            raise ValueError(f"{key}: week-ten baseline result changed")
        return path.parent
    return run_dir(dataset, variant, seed)


def verify_run(dataset: str, variant: str, seed: int, data, selection: dict) -> dict:
    model_name, weighting, objective = VARIANTS[variant]
    path = directory(dataset, variant, seed, selection)
    result_path = path / "result.json"
    checkpoint_path = path / "checkpoint.pt"
    archive_path = path / "source_snapshot.zip"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    config = asdict(BaselineConfig(
        model=model_name, device="cuda", epochs=100, seed=seed, weighting=weighting,
        objective=objective, learning_rate=RATES[(dataset, model_name)],
    ))
    if (
        result["status"] != "validation_only_pilot"
        or result["dataset"] != dataset
        or result["model"] != model_name
        or result["config"] != config
        or result["data_manifest_sha256"] != data.manifest_sha256
        or result["train_triples"] != len(data.train.triples)
        or result["validation_triples"] != len(data.validation.triples)
        or result["num_entities"] != data.num_entities
        or result["num_relations"] != data.num_relations
        or result["environment"]["device"] != "cuda"
        or result["environment"]["device_backend"] != "rocm"
    ):
        raise ValueError(f"{path}: unexpected configuration or provenance")
    if digest(checkpoint_path) != result["checkpoint_sha256"]:
        raise ValueError(f"{path}: checkpoint hash mismatch")
    if digest(archive_path) != result["source_snapshot_sha256"]:
        raise ValueError(f"{path}: source archive hash mismatch")
    with ZipFile(archive_path) as archive:
        if set(archive.namelist()) != set(SOURCE_HASHES) or result["source_sha256"] != SOURCE_HASHES:
            raise ValueError(f"{path}: source manifest mismatch")
        for name, expected in SOURCE_HASHES.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"{path}: archived {name} mismatch")
    if weighting in {"relation_permuted", "relation_loop_permuted"}:
        if data.train.confidence is None:
            raise ValueError(f"{path}: missing training confidence")
        weights, _ = normalize_training_confidence(data.train.confidence, len(data.train.triples))
        groups = data.train.triples[:, 1]
        if weighting == "relation_loop_permuted":
            groups = 2 * groups + (data.train.triples[:, 0] == data.train.triples[:, 2]).long()
        indices = relation_permutation(groups, seed + 300000)
        if not torch.equal(indices.sort().values, torch.arange(len(indices))) or not torch.equal(groups[indices], groups):
            raise ValueError(f"{path}: permutation is not a within-block bijection")
        permutation = result["positive_weighting"]["permutation"]
        expected_indices = hashlib.sha256(",".join(map(str, indices.tolist())).encode("ascii")).hexdigest()
        if (
            permutation["seed"] != seed + 300000
            or permutation["source_indices_sha256"] != expected_indices
            or permutation["changed_weights"] != int((weights[indices] != weights).sum().item())
        ):
            raise ValueError(f"{path}: permutation metadata mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        checkpoint["config"] != config
        or checkpoint["data_manifest_sha256"] != data.manifest_sha256
        or any(not torch.isfinite(value).all() for value in checkpoint["model_state_dict"].values())
    ):
        raise ValueError(f"{path}: invalid checkpoint metadata or tensor")

    history = result["history"]
    if not history or [row["epoch"] for row in history] != list(range(len(history))):
        raise ValueError(f"{path}: non-contiguous history")
    end = history[-1]["epoch"]
    if not 5 <= end <= 100:
        raise ValueError(f"{path}: invalid stopping epoch")
    validations = [row for row in history if "selection_metric" in row]
    if [row["epoch"] for row in validations] != [0, *range(5, end + 1, 5)]:
        raise ValueError(f"{path}: invalid validation schedule")
    if any(not math.isfinite(row["train_loss"]) for row in history[1:]):
        raise ValueError(f"{path}: non-finite loss")
    if any(not math.isfinite(row["selection_metric"]) for row in validations):
        raise ValueError(f"{path}: non-finite validation metric")
    metric_name = "distinct_confidence_ndcg_at_10" if dataset == "cn15k" else "filtered_validation_mrr"
    if result["selection_metric_name"] != metric_name:
        raise ValueError(f"{path}: wrong selection metric")
    for row in validations:
        stored = (
            row["validation"]["confidence_ranking"][metric_name]
            if dataset == "cn15k" else row["validation"]["filtered_ranking"]["both"]["mrr"]
        )
        if row["selection_metric"] != stored:
            raise ValueError(f"{path}: selection metric does not match the validation history")
    candidates = validations[1:]
    best = max(candidates, key=lambda row: row["selection_metric"])
    if best["epoch"] != result["best_epoch"] or best["selection_metric"] != result["best_validation_metric"]:
        raise ValueError(f"{path}: wrong best checkpoint metadata")
    stale = 0
    high = -math.inf
    for row in candidates:
        if row["selection_metric"] > high:
            high, stale = row["selection_metric"], 0
        else:
            stale += 1
        if stale >= 3 and row["epoch"] != end:
            raise ValueError(f"{path}: training continued after patience exhausted")
    if end < 100 and stale != 3:
        raise ValueError(f"{path}: premature stopping")
    factory = CoreTriplesFactory(
        mapped_triples=data.train.triples, num_entities=data.num_entities,
        num_relations=data.num_relations, create_inverse_triples=False,
    )
    model = create_baseline_model(model_name, factory, config["embedding_dim"], seed)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    if dataset == "cn15k":
        if data.validation.confidence is None:
            raise ValueError("Missing validation confidence")
        replay = confidence_ranking(model, data.train.triples, data.validation.triples, data.validation.confidence)
        recorded = best["validation"]["confidence_ranking"]
        for key in replay:
            assert_close(replay[key], recorded[key], f"{path} {key}")
        assert_close(replay[metric_name], best["selection_metric"], f"{path} checkpoint metric")
        if replay["distinct_confidence_queries"] != 783:
            raise ValueError(f"{path}: unexpected distinct-query count")
    else:
        replay = filtered_ranking(model, data.train.triples, data.validation.triples)
        for side in ("head", "tail", "both"):
            for key, value in replay[side].items():
                assert_close(value, result["filtered_validation_ranking"][side][key], f"{path} {side}/{key}")
        if replay["both"]["triples"] != 17526 or replay["both"]["ranks"] != 35052:
            raise ValueError(f"{path}: unexpected filtered-ranking denominator")
        assert_close(replay["both"]["mrr"], best["selection_metric"], f"{path} checkpoint metric")
    return {
        "dataset": dataset, "variant": variant, "seed": seed,
        "directory": str(path.relative_to(ROOT)),
        "result_sha256": digest(result_path),
        "checkpoint_sha256": digest(checkpoint_path),
        "source_snapshot_sha256": digest(archive_path),
        "config": config, "best_epoch": best["epoch"], "stopping_epoch": end,
        "best_validation_metric": best["selection_metric"],
        "initial_validation": history[0]["validation"],
        "elapsed_seconds": result["elapsed_seconds"],
    }


def main() -> None:
    if LOCK.exists():
        raise FileExistsError(f"Refusing to overwrite {LOCK}")
    verify_inputs()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    selection = json.loads((ROOT / "results" / "week10_learning_rate_selection.json").read_text(encoding="utf-8"))
    data = {
        dataset: load_training_data(ROOT / "data" / "processed" / dataset)
        for dataset in ("cn15k", "fb15k237")
    }
    runs = {}
    for dataset, variant, seed in all_runs():
        key = f"{dataset}_{variant}_{seed}"
        runs[key] = verify_run(dataset, variant, seed, data[dataset], selection)
        print(f"Verified {key}", flush=True)
    for dataset, variants in (
        ("cn15k", (("d0", "d1", "d2", "d2s", "d3"), ("t0", "t1"))),
        ("fb15k237", (("d0",), ("t0",))),
    ):
        for group in variants:
            for seed in SEEDS:
                initial = runs[f"{dataset}_{group[0]}_{seed}"]["initial_validation"]
                for variant in group[1:]:
                    if runs[f"{dataset}_{variant}_{seed}"]["initial_validation"] != initial:
                        raise ValueError(f"{dataset}/{variant}/{seed}: initial validation differs")
    locked = {
        "status": "frozen_before_test_evaluation",
        "preregistration_sha256": PLAN_SHA256,
        "pretest_correction_sha256": digest(ROOT / "research" / "week11_pretest_correction.md"),
        "week10_selection_sha256": WEEK10_SHA256,
        "lock_source_sha256": digest(Path(__file__)),
        "evaluation_source_sha256": digest(EVALUATOR),
        "evaluation_tests_sha256": digest(TESTS),
        "training_source_sha256": SOURCE_HASHES,
        "runs": runs,
    }
    with LOCK.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(locked, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Locked {len(runs)} verified checkpoints in {LOCK}", flush=True)


if __name__ == "__main__":
    main()
