"""Reproduce the week-seven seed-42 results and inspect selection-only differences."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import torch
from pykeen.evaluation import RankBasedEvaluator
from pykeen.evaluation.ranks import Ranks
from pykeen.triples import CoreTriplesFactory
from pykeen.typing import MappedTriples, Target

from src.metrics import graded_ndcg
from src.model import BaselineModel, create_baseline_model
from src.processed import TrainingData, load_training_data


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed" / "cn15k"
RUNS = {
    "uniform": ROOT / "results" / "week07_cn15k_distmult_uniform_gpu_seed42_e20",
    "confidence": ROOT / "results" / "week07_cn15k_distmult_confidence_gpu_seed42_e20",
}
ARCHIVE = ROOT / "research" / "week07_source_snapshot.zip"
ARCHIVE_SHA256 = "a9be89ef0ff7518de0efe9086b07ef06ed08cb3129b3783b53750bbf6f1a7692"
STRATA = ("self_loop", "reverse_in_train", "other_non_self_loop")
Triple = tuple[int, int, int]
Query = tuple[int, int]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def query_ndcg(model: BaselineModel, data: TrainingData) -> dict[Query, tuple[float, bool]]:
    confidence = data.validation.confidence
    if confidence is None or len(confidence) != len(data.validation.triples):
        raise ValueError("Validation triples require aligned confidences")
    training_tails: dict[Query, list[int]] = defaultdict(list)
    for head, relation, tail in data.train.triples.tolist():
        training_tails[head, relation].append(tail)
    groups: dict[Query, list[tuple[int, float]]] = defaultdict(list)
    for (head, relation, tail), gain in zip(
        data.validation.triples.tolist(), confidence.tolist(), strict=True
    ):
        groups[head, relation].append((tail, gain))

    values = {}
    queries = sorted(groups)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(queries), 128):
            batch = queries[start:start + 128]
            scores = model.score_t(torch.tensor(batch, dtype=torch.long), slice_size=1024)
            for index, query in enumerate(batch):
                targets, gains = zip(*groups[query], strict=True)
                blocked = training_tails.get(query, [])
                if set(targets) & set(blocked):
                    raise ValueError(f"Validation targets overlap training for query {query}")
                if blocked:
                    scores[index, blocked] = -torch.inf
                values[query] = (
                    graded_ndcg(scores[index], list(targets), list(gains)),
                    len(set(gains)) > 1,
                )
    return values


def paired_query_bootstrap(
    uniform: dict[Query, tuple[float, bool]],
    confidence: dict[Query, tuple[float, bool]],
    *,
    resamples: int = 2000,
    seed: int = 70042,
) -> dict:
    if uniform.keys() != confidence.keys() or resamples <= 0 or seed < 0:
        raise ValueError("Paired query keys, resample count, or seed are invalid")
    differences = []
    for query in sorted(uniform):
        baseline, baseline_distinct = uniform[query]
        weighted, weighted_distinct = confidence[query]
        if baseline_distinct != weighted_distinct:
            raise ValueError(f"Distinct-confidence status differs for query {query}")
        if baseline_distinct:
            differences.append(weighted - baseline)
    if not differences or any(not math.isfinite(value) for value in differences):
        raise ValueError("Distinct-confidence paired differences must be nonempty and finite")
    values = torch.tensor(differences, dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randint(len(values), (resamples, len(values)), generator=generator)
    means = values[indices].mean(dim=1)
    quantiles = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64))
    return {
        "queries": len(differences),
        "mean_d1_minus_d0": math.fsum(differences) / len(differences),
        "positive": sum(value > 0 for value in differences),
        "negative": sum(value < 0 for value in differences),
        "unchanged": sum(value == 0 for value in differences),
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
        "percentile_95_interval": quantiles.tolist(),
    }


def edge_strata(training: torch.Tensor, validation: torch.Tensor) -> dict[str, list[Triple]]:
    known = set(map(tuple, training.tolist()))
    groups: dict[str, list[Triple]] = {name: [] for name in STRATA}
    for head, relation, tail in validation.tolist():
        if head == tail:
            name = "self_loop"
        elif (tail, relation, head) in known:
            name = "reverse_in_train"
        else:
            name = "other_non_self_loop"
        groups[name].append((head, relation, tail))
    return groups


class CapturingRankEvaluator(RankBasedEvaluator):
    def __init__(self) -> None:
        super().__init__(filtered=True)
        self.details: dict[str, dict[Triple, float]] = {"head": {}, "tail": {}}

    def process_scores_(
        self,
        hrt_batch: MappedTriples,
        target: Target,
        scores: torch.FloatTensor,
        true_scores: torch.FloatTensor | None = None,
        dense_positive_mask: torch.FloatTensor | None = None,
    ) -> None:
        if true_scores is None or target not in self.details:
            raise ValueError("Expected head or tail scores with target scores")
        super().process_scores_(hrt_batch, target, scores, true_scores, dense_positive_mask)
        ranks = Ranks.from_scores(true_score=true_scores, all_scores=scores).realistic.tolist()
        for row, rank in zip(hrt_batch.tolist(), ranks, strict=True):
            triple = (row[0], row[1], row[2])
            if triple in self.details[target]:
                raise ValueError(f"Duplicate validation triple: {triple}")
            self.details[target][triple] = float(rank)


def capture_filtered_ranks(
    model: BaselineModel, data: TrainingData
) -> tuple[dict[str, dict], dict[str, dict[Triple, float]]]:
    evaluator = CapturingRankEvaluator()
    result = evaluator.evaluate(
        model=model,
        mapped_triples=data.validation.triples,
        additional_filter_triples=data.train.triples,
        batch_size=128,
        slice_size=512,
        use_tqdm=False,
    )
    expected = set(map(tuple, data.validation.triples.tolist()))
    if any(set(evaluator.details[side]) != expected for side in ("head", "tail")):
        raise RuntimeError("Captured ranks do not cover the complete validation split")
    metrics = {
        side: {
            "mrr": float(result.get_metric(f"{side}.realistic.mean_reciprocal_rank")),
            "hits_at_1": float(result.get_metric(f"{side}.realistic.hits_at_1")),
            "hits_at_3": float(result.get_metric(f"{side}.realistic.hits_at_3")),
            "hits_at_10": float(result.get_metric(f"{side}.realistic.hits_at_10")),
        }
        for side in ("head", "tail", "both")
    }
    return metrics, evaluator.details


def subgroup_metrics(triples: list[Triple], ranks: dict[str, dict[Triple, float]]) -> dict:
    if not triples:
        return {"triples": 0, "head": None, "tail": None, "both": None}

    def summarize(values: list[float]) -> dict[str, float]:
        return {
            "mrr": math.fsum(1.0 / rank for rank in values) / len(values),
            **{
                f"hits_at_{k}": sum(rank <= k for rank in values) / len(values)
                for k in (1, 3, 10)
            },
        }

    heads = [ranks["head"][triple] for triple in triples]
    tails = [ranks["tail"][triple] for triple in triples]
    return {
        "triples": len(triples),
        "head": summarize(heads),
        "tail": summarize(tails),
        "both": summarize(heads + tails),
    }


def load_run(name: str, data: TrainingData) -> tuple[dict, BaselineModel]:
    directory = RUNS[name]
    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    if result["dataset"] != "cn15k" or result["data_manifest_sha256"] != data.manifest_sha256:
        raise ValueError(f"{name}: result and data manifest do not match")
    if result["model"] != "distmult" or result["config"]["weighting"] != name:
        raise ValueError(f"{name}: unexpected model or weighting")
    checkpoint_path = directory / "checkpoint.pt"
    if sha256(checkpoint_path) != result["checkpoint_sha256"]:
        raise ValueError(f"{name}: checkpoint SHA-256 mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["config"] != result["config"] or checkpoint["data_manifest_sha256"] != data.manifest_sha256:
        raise ValueError(f"{name}: checkpoint metadata mismatch")
    if sha256(ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError("Historical source archive SHA-256 mismatch")
    with ZipFile(ARCHIVE) as archive:
        if set(archive.namelist()) != set(result["source_sha256"]):
            raise ValueError(f"{name}: historical source archive entries do not match")
        for filename, expected in result["source_sha256"].items():
            if hashlib.sha256(archive.read(filename)).hexdigest() != expected:
                raise ValueError(f"{name}: historical source hash mismatch for {filename}")
    factory = CoreTriplesFactory(
        mapped_triples=data.train.triples,
        num_entities=data.num_entities,
        num_relations=data.num_relations,
        create_inverse_triples=False,
    )
    config = result["config"]
    model = create_baseline_model("distmult", factory, config["embedding_dim"], config["seed"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return result, model


def assert_close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8):
        raise RuntimeError(f"{label} differs from the original: {actual} != {expected}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "week07_review_validation_diagnostics.json"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    torch.set_num_threads(4)
    data = load_training_data(DATA_DIR)
    loaded = {name: load_run(name, data) for name in RUNS}
    configs = [{key: value for key, value in result["config"].items() if key != "weighting"}
               for result, _ in loaded.values()]
    if configs[0] != configs[1]:
        raise ValueError("The paired runs differ in settings other than weighting")
    strata = edge_strata(data.train.triples, data.validation.triples)
    analyses = {}
    query_values = {}
    subgroup_results = {name: {} for name in STRATA}
    for name, (original, model) in loaded.items():
        values = query_ndcg(model, data)
        query_values[name] = values
        all_values = [value for value, _ in values.values()]
        distinct_values = [value for value, distinct in values.values() if distinct]
        if not all_values or not distinct_values:
            raise ValueError("No validation queries or no distinct-confidence queries")
        confidence_metrics = {
            "all_queries": len(all_values),
            "all_ndcg_at_10": math.fsum(all_values) / len(all_values),
            "distinct_confidence_queries": len(distinct_values),
            "distinct_confidence_ndcg_at_10": math.fsum(distinct_values) / len(distinct_values),
        }
        original_selection = next(
            record["validation"]["confidence_ranking"]
            for record in original["history"] if record["epoch"] == original["best_epoch"]
        )
        for metric, actual in confidence_metrics.items():
            assert_close(actual, original_selection[metric], f"{name} {metric}")
        ranking, ranks = capture_filtered_ranks(model, data)
        for side in ranking:
            for metric, actual in ranking[side].items():
                assert_close(actual, original["filtered_validation_ranking"][side][metric], f"{name} {side} {metric}")
        all_subgroup = subgroup_metrics(sum(strata.values(), []), ranks)
        for side in ranking:
            for metric, actual in ranking[side].items():
                assert_close(all_subgroup[side][metric], actual, f"{name} captured {side} {metric}")
        for stratum, triples in strata.items():
            subgroup_results[stratum][name] = subgroup_metrics(triples, ranks)
        analyses[name] = {
            "result_sha256": sha256(RUNS[name] / "result.json"),
            "checkpoint_sha256": sha256(RUNS[name] / "checkpoint.pt"),
            "best_epoch": original["best_epoch"],
            "confidence_ranking": confidence_metrics,
            "filtered_validation_ranking": ranking,
        }
        print(f"Reproduced {name}: nDCG={confidence_metrics['distinct_confidence_ndcg_at_10']:.8f}, "
              f"MRR={ranking['both']['mrr']:.8f}", flush=True)
    output = {
        "status": "exploratory_validation_selection_only",
        "data_manifest_sha256": data.manifest_sha256,
        "historical_source_archive_sha256": sha256(ARCHIVE),
        "diagnostic_source_sha256": sha256(Path(__file__)),
        "evaluation_source_sha256": {
            name: sha256(ROOT / "src" / name) for name in ("model.py", "metrics.py", "processed.py")
        },
        "environment": {
            "torch": str(torch.__version__),
            "pykeen": importlib.metadata.version("pykeen"),
            "device": "cpu",
            "threads": 4,
        },
        "runs": analyses,
        "paired_distinct_query_bootstrap": paired_query_bootstrap(
            query_values["uniform"], query_values["confidence"]
        ),
        "edge_strata": subgroup_results,
        "limitations": [
            "Validation was also used for checkpoint selection; bootstrap conditions on selected checkpoints.",
            "Graph queries may be dependent; the query bootstrap does not prove a test-set effect.",
            "Reverse-edge strata are exploratory and use train plus all validation-selection positives for filtering.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(output, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Saved validation-only diagnostics to {args.output}", flush=True)


if __name__ == "__main__":
    main()
