"""Train link-prediction baselines using only training and selection splits."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from pykeen.triples import CoreTriplesFactory
from torch.nn import functional

from src.metrics import confidence_ranking, filtered_ranking
from src.model import create_baseline_model
from src.processed import TrainingData, load_training_data


def _read_training_sources() -> dict[str, bytes]:
    directory = Path(__file__).parent
    return {
        filename: (directory / filename).read_bytes()
        for filename in ("train_distmult.py", "model.py", "metrics.py", "processed.py")
    }


def _source_hashes(sources: dict[str, bytes]) -> dict[str, str]:
    return {name: hashlib.sha256(content).hexdigest() for name, content in sources.items()}


@dataclass(frozen=True)
class BaselineConfig:
    model: str = "distmult"
    device: str = "cpu"
    embedding_dim: int = 64
    batch_size: int = 1024
    negatives_per_positive: int = 5
    learning_rate: float = 0.001
    weight_decay: float = 0.00001
    epochs: int = 5
    validation_interval: int = 5
    patience: int = 3
    seed: int = 42
    threads: int = 4
    weighting: str = "uniform"
    permutation_seed: int | None = None
    objective: str = "classification"

    def validate(self) -> None:
        if self.model not in {"distmult", "transe"}:
            raise ValueError(f"Unknown baseline model: {self.model}")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"Unknown device: {self.device}")
        if self.weighting not in {"uniform", "confidence", "relation_permuted", "relation_loop_permuted"}:
            raise ValueError(f"Unknown positive weighting: {self.weighting}")
        if self.objective not in {"classification", "confidence_regression"}:
            raise ValueError(f"Unknown training objective: {self.objective}")
        if self.objective == "confidence_regression":
            if self.model != "distmult":
                raise ValueError("Confidence regression is implemented as a DistMult control")
            if self.weighting != "uniform":
                raise ValueError("Confidence regression cannot be combined with positive weighting")
        if self.permutation_seed is not None:
            if self.weighting not in {"relation_permuted", "relation_loop_permuted"}:
                raise ValueError("A permutation seed requires a permuted weighting mode")
            if not 0 <= self.permutation_seed < 2**64:
                raise ValueError("Permutation seed must be in [0, 2**64)")
        integer_fields = (
            self.embedding_dim,
            self.batch_size,
            self.negatives_per_positive,
            self.epochs,
            self.validation_interval,
            self.patience,
            self.threads,
        )
        if any(value <= 0 for value in integer_fields):
            raise ValueError("Dimensions, batch sizes, counts, epochs, patience, and threads must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative")
        if self.seed < 0:
            raise ValueError("Seed must be nonnegative")


def _encode(triples: torch.Tensor, num_entities: int, num_relations: int) -> torch.Tensor:
    return (triples[:, 0] * num_relations + triples[:, 1]) * num_entities + triples[:, 2]


def _get_cuda_device() -> torch.device | None:
    if not torch.cuda.is_available():
        return None
    device = torch.device("cuda")
    probe = torch.ones(1, device=device) + 1
    if probe.item() != 2:
        raise RuntimeError(f"GPU device probe failed for {device}")
    return device


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        device = _get_cuda_device()
        if device is None:
            raise RuntimeError("GPU requested, but no CUDA/ROCm device is available")
        return device
    if name == "auto":
        return _get_cuda_device() or torch.device("cpu")
    raise ValueError(f"Unknown device: {name}")


def validate_training_confidence(
    confidence: torch.Tensor | None, expected_count: int
) -> torch.Tensor:
    if confidence is None:
        raise ValueError("Confidence-based training requires training confidence values")
    if expected_count <= 0 or confidence.ndim != 1 or len(confidence) != expected_count:
        raise ValueError("Training confidence must be a nonempty vector aligned with the training triples")
    confidence = confidence.to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any():
        raise ValueError("Training confidence must be finite and in [0, 1]")
    return confidence


def normalize_training_confidence(
    confidence: torch.Tensor | None, expected_count: int
) -> tuple[torch.Tensor, float]:
    confidence = validate_training_confidence(confidence, expected_count)
    mean = float(confidence.mean().item())
    if mean <= 0:
        raise ValueError("Mean training confidence must be positive")
    weights = (confidence / mean).to(dtype=torch.float32)
    if not torch.isfinite(weights).all():
        raise ValueError("Normalized training weights must be finite")
    return weights, mean


def relation_permutation(relations: torch.Tensor, seed: int) -> torch.Tensor:
    if relations.ndim != 1 or not relations.numel() or relations.dtype != torch.long:
        raise ValueError("Relations must be a nonempty vector of integer IDs")
    if not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise ValueError("Permutation seed must be in [0, 2**64)")
    relations = relations.to(device="cpu")
    if (relations < 0).any():
        raise ValueError("Relation IDs must be nonnegative")
    ordered = torch.argsort(relations, stable=True)
    _, counts = torch.unique_consecutive(relations[ordered], return_counts=True)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    source_indices = torch.empty_like(ordered)
    start = 0
    for count in counts.tolist():
        positions = ordered[start:start + count]
        source_indices[positions] = positions[torch.randperm(count, generator=generator)]
        start += count
    return source_indices


def positive_negative_loss(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    weights: torch.Tensor | None,
) -> torch.Tensor:
    if not positive_scores.numel() or not negative_scores.numel():
        raise ValueError("Positive and negative scores must be nonempty")
    positive_losses = functional.softplus(-positive_scores).reshape(-1)
    if weights is not None:
        if weights.ndim != 1 or len(weights) != len(positive_losses):
            raise ValueError("Positive weights must be a vector aligned with positive scores")
        positive_losses = weights * positive_losses
    return positive_losses.mean() + functional.softplus(negative_scores).mean()


def confidence_regression_loss(
    positive_scores: torch.Tensor,
    negative_scores: torch.Tensor,
    confidence: torch.Tensor,
) -> torch.Tensor:
    if not positive_scores.numel() or not negative_scores.numel():
        raise ValueError("Positive and negative scores must be nonempty")
    if confidence.ndim != 1 or len(confidence) != positive_scores.numel():
        raise ValueError("Confidence targets must be a vector aligned with positive scores")
    if not torch.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any():
        raise ValueError("Confidence targets must be finite and in [0, 1]")
    if not torch.isfinite(positive_scores).all() or not torch.isfinite(negative_scores).all():
        raise ValueError("Regression scores must be finite")
    targets = confidence.to(device=positive_scores.device, dtype=positive_scores.dtype)
    positive_predictions = torch.sigmoid(positive_scores).reshape(-1)
    return (positive_predictions - targets).square().mean() + torch.sigmoid(negative_scores).square().mean()


class FilteredNegativeSampler:
    def __init__(self, training: torch.Tensor, num_entities: int, num_relations: int) -> None:
        if num_entities <= 0 or num_relations <= 0:
            raise ValueError("Entity and relation counts must be positive")
        if num_entities * num_entities * num_relations > 2**63 - 1:
            raise ValueError("Triple encoding would overflow int64")
        if training.ndim != 2 or training.shape[1] != 3 or not len(training):
            raise ValueError("Expected a nonempty training tensor with three columns")
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.known = torch.sort(_encode(training, num_entities, num_relations)).values

    def sample(
        self, positives: torch.Tensor, count: int, generator: torch.Generator, max_rounds: int = 100
    ) -> torch.Tensor:
        if positives.ndim != 2 or positives.shape[1] != 3 or count <= 0 or max_rounds <= 0:
            raise ValueError("Expected triples, a positive sample count, and a positive retry limit")
        originals = positives.repeat_interleave(count, dim=0)
        negatives = originals.clone()
        pending = torch.arange(len(originals))
        sides = torch.randint(0, 2, (len(originals),), generator=generator)
        for _ in range(max_rounds):
            if not len(pending):
                break
            proposals = originals[pending].clone()
            entities = torch.randint(0, self.num_entities, (len(pending),), generator=generator)
            proposals[:, 0] = torch.where(sides[pending] == 0, entities, proposals[:, 0])
            proposals[:, 2] = torch.where(sides[pending] == 1, entities, proposals[:, 2])
            codes = _encode(proposals, self.num_entities, self.num_relations)
            indices = torch.searchsorted(self.known, codes)
            known = (indices < len(self.known)) & (
                self.known[indices.clamp(max=len(self.known) - 1)] == codes
            )
            invalid = known | (proposals == originals[pending]).all(dim=1)
            negatives[pending[~invalid]] = proposals[~invalid]
            pending = pending[invalid]
        if len(pending):
            triple = originals[pending[0]].tolist()
            raise RuntimeError(f"Unable to generate a filtered negative for {triple} in {max_rounds} rounds")
        return negatives.reshape(len(positives), count, 3)


def _peak_memory_bytes() -> int:
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("page_fault_count", wintypes.DWORD),
                ("peak_working_set", ctypes.c_size_t),
                ("working_set", ctypes.c_size_t),
                ("quota_peak_paged_pool", ctypes.c_size_t),
                ("quota_paged_pool", ctypes.c_size_t),
                ("quota_peak_nonpaged_pool", ctypes.c_size_t),
                ("quota_nonpaged_pool", ctypes.c_size_t),
                ("pagefile", ctypes.c_size_t),
                ("peak_pagefile", ctypes.c_size_t),
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        api = ctypes.WinDLL("psapi", use_last_error=True)
        api.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        api.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.peak_working_set)

    import resource

    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(maximum if sys.platform == "darwin" else maximum * 1024)


def fit_baseline(data: TrainingData, config: BaselineConfig) -> tuple[dict, dict]:
    sources = _read_training_sources()
    config.validate()
    if data.dataset not in {"cn15k", "fb15k237"}:
        raise ValueError(f"Unsupported baseline dataset: {data.dataset}")
    if (data.dataset == "cn15k") != (data.validation.confidence is not None):
        raise ValueError("Validation confidence does not match the benchmark's label format")
    train_weights = None
    train_confidence = None
    regression_info = None
    weighting_info: dict[str, object] = {
        "mode": config.weighting,
        "train_mean_confidence": None,
    }
    if config.objective == "confidence_regression":
        if data.dataset != "cn15k":
            raise ValueError("Confidence regression requires CN15K training confidences")
        confidence = validate_training_confidence(
            data.train.confidence, expected_count=len(data.train.triples)
        )
        regression_info = {
            "train_mean_confidence": float(confidence.mean().item()),
            "min_confidence": float(confidence.min().item()),
            "max_confidence": float(confidence.max().item()),
        }
        train_confidence = confidence.to(dtype=torch.float32)
    if config.weighting in {"confidence", "relation_permuted", "relation_loop_permuted"}:
        if data.dataset != "cn15k":
            raise ValueError("Confidence weighting requires CN15K training confidences")
        confidence = data.train.confidence
        train_weights, mean = normalize_training_confidence(
            confidence, expected_count=len(data.train.triples)
        )
        weighting_info.update(
            train_mean_confidence=mean,
            min_weight=float(train_weights.min().item()),
            max_weight=float(train_weights.max().item()),
        )
        if config.weighting in {"relation_permuted", "relation_loop_permuted"}:
            assert confidence is not None
            seed = config.permutation_seed if config.permutation_seed is not None else config.seed + 300_000
            groups = data.train.triples[:, 1]
            if config.weighting == "relation_loop_permuted":
                is_loop = data.train.triples[:, 0] == data.train.triples[:, 2]
                groups = 2 * groups + is_loop.to(dtype=torch.long)
            indices = relation_permutation(groups, seed)
            permuted_weights = train_weights[indices]
            confidence = confidence.to(device="cpu")
            permutation_info: dict[str, object] = {
                "seed": seed,
                "source_indices_sha256": hashlib.sha256(
                    ",".join(map(str, indices.tolist())).encode("ascii")
                ).hexdigest(),
                "moved_indices": int((indices != torch.arange(len(indices))).sum().item()),
                "changed_confidences": int((confidence[indices] != confidence).sum().item()),
                "changed_weights": int((permuted_weights != train_weights).sum().item()),
            }
            if config.weighting == "relation_loop_permuted":
                permutation_info["grouping"] = "relation_and_self_loop"
            weighting_info["permutation"] = permutation_info
            train_weights = permuted_weights
    device = resolve_device(config.device)
    print(f"Using device: {device}", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(device.type == "cpu")
    factory = CoreTriplesFactory(
        mapped_triples=data.train.triples,
        num_entities=data.num_entities,
        num_relations=data.num_relations,
        create_inverse_triples=False,
    )
    model = create_baseline_model(
        config.model, factory, embedding_dim=config.embedding_dim, seed=config.seed
    ).to(device)
    evaluation_model = (
        model
        if device.type == "cpu"
        else create_baseline_model(config.model, factory, embedding_dim=config.embedding_dim, seed=config.seed)
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    sampler = FilteredNegativeSampler(data.train.triples, data.num_entities, data.num_relations)
    shuffle_rng = torch.Generator().manual_seed(config.seed + 100_000)
    negative_rng = torch.Generator().manual_seed(config.seed + 200_000)
    start = time.perf_counter()

    def evaluate_selection() -> tuple[dict, float, str]:
        if evaluation_model is not model:
            evaluation_model.load_state_dict(
                {key: value.detach().cpu() for key, value in model.state_dict().items()}
            )
        if data.validation.confidence is not None:
            metrics = {
                "confidence_ranking": confidence_ranking(
                    evaluation_model,
                    data.train.triples,
                    data.validation.triples,
                    data.validation.confidence,
                )
            }
            metric_name = "distinct_confidence_ndcg_at_10"
            score = metrics["confidence_ranking"][metric_name]
        else:
            metrics = {
                "filtered_ranking": filtered_ranking(
                    evaluation_model, data.train.triples, data.validation.triples
                )
            }
            metric_name = "filtered_validation_mrr"
            score = metrics["filtered_ranking"]["both"]["mrr"]
        return metrics, score, metric_name

    initial_metrics, initial_metric, selection_metric_name = evaluate_selection()
    history = [
        {
            "epoch": 0,
            "validation": initial_metrics,
            "selection_metric": initial_metric,
        }
    ]
    best_metric = -math.inf
    best_epoch = 0
    best_state = None
    stale = 0
    print(json.dumps(history[0]), flush=True)

    for epoch in range(1, config.epochs + 1):
        model.train()
        permutation = torch.randperm(len(data.train.triples), generator=shuffle_rng)
        total_loss = 0.0
        for indices in permutation.split(config.batch_size):
            positives = data.train.triples[indices]
            negatives = sampler.sample(positives, config.negatives_per_positive, negative_rng)
            optimizer.zero_grad(set_to_none=True)
            pos_scores = model.score_hrt(positives.to(device))
            neg_scores = model.score_hrt(negatives.reshape(-1, 3).to(device))
            if train_confidence is not None:
                loss = confidence_regression_loss(pos_scores, neg_scores, train_confidence[indices])
            else:
                weights = None if train_weights is None else train_weights[indices].to(device)
                loss = positive_negative_loss(pos_scores, neg_scores, weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            model.post_parameter_update()
            total_loss += loss.detach().item() * len(positives)
        record = {"epoch": epoch, "train_loss": total_loss / len(data.train.triples)}
        if epoch % config.validation_interval == 0 or epoch == config.epochs:
            metrics, metric, metric_name = evaluate_selection()
            if metric_name != selection_metric_name:
                raise RuntimeError("Validation selection metric changed during training")
            record["validation"] = metrics
            record["selection_metric"] = metric
            if metric > best_metric:
                best_metric = metric
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
        history.append(record)
        print(json.dumps(record), flush=True)
        if stale >= config.patience:
            break
    if best_state is None:
        raise RuntimeError("Training completed without a validation checkpoint")
    evaluation_model.load_state_dict(best_state)
    ranking = filtered_ranking(evaluation_model, data.train.triples, data.validation.triples)
    elapsed = time.perf_counter() - start
    if sources != _read_training_sources():
        raise RuntimeError("Training source files changed during the run; refusing to save misleading provenance")
    initializers = {
        "distmult": {
            "entities": "PyKEEN xavier_uniform",
            "entity_constrainer": None,
            "relations": "PyKEEN xavier_normal_norm",
        },
        "transe": {
            "entities": "PyKEEN xavier_uniform",
            "entity_constrainer": "L2 normalization",
            "relations": "PyKEEN xavier_uniform_norm",
        },
    }
    result = {
        "status": "validation_only_pilot",
        "dataset": data.dataset,
        "model": config.model,
        "config": asdict(config),
        "positive_weighting": weighting_info,
        "confidence_regression": regression_info,
        "data_manifest_sha256": data.manifest_sha256,
        "train_triples": len(data.train.triples),
        "validation_triples": len(data.validation.triples),
        "num_entities": data.num_entities,
        "num_relations": data.num_relations,
        "best_epoch": best_epoch,
        "selection_metric_name": selection_metric_name,
        "best_validation_metric": best_metric,
        "filtered_validation_ranking": ranking,
        "history": history,
        "elapsed_seconds": elapsed,
        "peak_working_set_bytes": _peak_memory_bytes(),
        "peak_gpu_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "device": str(device),
            "device_backend": (
                "rocm" if device.type == "cuda" and torch.version.hip is not None else device.type
            ),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": str(torch.__version__),
            "hip": torch.version.hip,
            "pykeen": importlib.metadata.version("pykeen"),
            "installed_packages": dict(
                sorted(
                    (distribution.metadata["Name"], distribution.version)
                    for distribution in importlib.metadata.distributions()
                )
            ),
            "pid": os.getpid(),
        },
        "source_sha256": _source_hashes(sources),
        "initialization": {
            **initializers[config.model],
            "pykeen_regularizer": None,
            "global_bias": 0.0,
        },
        "negative_sampling": (
            "Uniform head/tail corruption with replacement; reject the original and training positives only."
        ),
    }
    return result, best_state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data") / "processed" / "cn15k")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", choices=("distmult", "transe"), default="distmult")
    parser.add_argument(
        "--weighting",
        choices=("uniform", "confidence", "relation_permuted", "relation_loop_permuted"),
        default="uniform",
    )
    parser.add_argument(
        "--objective", choices=("classification", "confidence_regression"), default="classification"
    )
    parser.add_argument("--permutation-seed", type=int)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="cpu"
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    config = BaselineConfig(
        model=args.model,
        device=args.device,
        weighting=args.weighting,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
        threads=args.threads,
        permutation_seed=args.permutation_seed,
        objective=args.objective,
    )
    config.validate()
    data = load_training_data(args.data_dir)
    if args.objective == "confidence_regression":
        default_name = f"week09_{data.dataset}_{args.model}_confidence_regression"
    elif args.weighting == "uniform":
        default_name = f"week06_{data.dataset}_{args.model}"
    elif args.weighting == "confidence":
        default_name = f"week07_{data.dataset}_{args.model}_confidence"
    elif args.weighting == "relation_permuted":
        default_name = f"week08_{data.dataset}_{args.model}_relation_permuted"
    else:
        default_name = f"week09_{data.dataset}_{args.model}_relation_loop_permuted"
    output_dir = args.output_dir or Path("results") / default_name
    result_path = output_dir / "result.json"
    checkpoint_path = output_dir / "checkpoint.pt"
    source_snapshot_path = output_dir / "source_snapshot.zip"
    if result_path.exists() or checkpoint_path.exists() or source_snapshot_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing run in {output_dir}")
    result, state = fit_baseline(data, config)
    sources = _read_training_sources()
    if _source_hashes(sources) != result["source_sha256"]:
        raise RuntimeError("Training source files changed before saving the run")
    output_dir.mkdir(parents=True, exist_ok=True)
    with source_snapshot_path.open("xb") as file, ZipFile(file, "w", compression=ZIP_DEFLATED) as archive:
        for filename, content in sources.items():
            archive.writestr(filename, content)
    result["source_snapshot_sha256"] = hashlib.sha256(source_snapshot_path.read_bytes()).hexdigest()
    with checkpoint_path.open("xb") as file:
        torch.save(
            {
                "model_state_dict": state,
                "config": asdict(config),
                "data_manifest_sha256": data.manifest_sha256,
            },
            file,
        )
    result["checkpoint_sha256"] = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    with result_path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(f"Saved validation-only results to {result_path}", flush=True)


if __name__ == "__main__":
    main()
