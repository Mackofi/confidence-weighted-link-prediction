"""Compare archived and optimized CPU TransE on the same validation checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import types
from pathlib import Path
from zipfile import ZipFile

import torch
from pykeen.triples import CoreTriplesFactory

from research.week04_07_validation_diagnostics import (
    DATA_DIR,
    ROOT,
    capture_filtered_ranks,
    query_ndcg,
    sha256,
)
from src.model import create_baseline_model
from src.processed import load_training_data


OLD_RUN = ROOT / "results" / "week06_cn15k_transe"
ARCHIVED_RUN = ROOT / "results" / "week08_cn15k_distmult_relation_permuted_gpu_seed42_e20"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "week09_transe_scoring_benchmark.json"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    torch.set_num_threads(4)
    data = load_training_data(DATA_DIR)
    archived_result = json.loads((ARCHIVED_RUN / "result.json").read_text(encoding="utf-8"))
    archive_path = ARCHIVED_RUN / "source_snapshot.zip"
    if sha256(archive_path) != archived_result["source_snapshot_sha256"]:
        raise ValueError("Archived source SHA-256 mismatch")
    with ZipFile(archive_path) as archive:
        old_source = archive.read("model.py")
    if hashlib.sha256(old_source).hexdigest() != archived_result["source_sha256"]["model.py"]:
        raise ValueError("Archived model source SHA-256 mismatch")
    archived_model = types.ModuleType("week08_archived_model")
    exec(compile(old_source, "week08_source_snapshot\\model.py", "exec"), archived_model.__dict__)

    original = json.loads((OLD_RUN / "result.json").read_text(encoding="utf-8"))
    checkpoint_path = OLD_RUN / "checkpoint.pt"
    if sha256(checkpoint_path) != original["checkpoint_sha256"]:
        raise ValueError("Historical checkpoint SHA-256 mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        checkpoint["data_manifest_sha256"] != data.manifest_sha256
        or original["data_manifest_sha256"] != data.manifest_sha256
        or checkpoint["config"] != original["config"]
    ):
        raise ValueError("Historical checkpoint or dataset metadata mismatch")
    config = checkpoint["config"]
    factory = CoreTriplesFactory(
        mapped_triples=data.train.triples,
        num_entities=data.num_entities,
        num_relations=data.num_relations,
        create_inverse_triples=False,
    )
    old_model = archived_model.TransEWithBias(factory, config["embedding_dim"], config["seed"])
    new_model = create_baseline_model("transe", factory, config["embedding_dim"], config["seed"])
    old_model.load_state_dict(checkpoint["model_state_dict"])
    new_model.load_state_dict(checkpoint["model_state_dict"])
    old_model.eval()
    new_model.eval()

    sample = data.validation.triples[:128]
    with torch.no_grad():
        old_tails = old_model.score_t(sample[:, :2], slice_size=512)
        new_tails = new_model.score_t(sample[:, :2], slice_size=512)
        old_heads = old_model.score_h(sample[:, 1:], slice_size=512)
        new_heads = new_model.score_h(sample[:, 1:], slice_size=512)
    max_difference = max(
        float((old_tails - new_tails).abs().max()),
        float((old_heads - new_heads).abs().max()),
    )
    if not torch.equal(old_tails, new_tails) or not torch.equal(old_heads, new_heads):
        raise RuntimeError(f"Sample candidate scores differ; maximum difference {max_difference}")

    evaluations = {}
    timings = {}
    for label, model in (("archived", old_model), ("optimized", new_model)):
        start = time.perf_counter()
        queries = query_ndcg(model, data)
        query_seconds = time.perf_counter() - start
        start = time.perf_counter()
        metrics, ranks = capture_filtered_ranks(model, data)
        rank_seconds = time.perf_counter() - start
        evaluations[label] = (queries, metrics, ranks)
        timings[label] = {"query_ndcg_seconds": query_seconds, "filtered_ranking_seconds": rank_seconds}
        print(f"{label}: query {query_seconds:.3f}s, filtered ranks {rank_seconds:.3f}s", flush=True)

    old_queries, old_metrics, old_ranks = evaluations["archived"]
    new_queries, new_metrics, new_ranks = evaluations["optimized"]
    if old_queries != new_queries or old_ranks != new_ranks or old_metrics != new_metrics:
        raise RuntimeError("Archived and optimized full-validation outputs differ")
    distinct = [value for value, is_distinct in old_queries.values() if is_distinct]
    if not math.isclose(
        math.fsum(distinct) / len(distinct), original["best_validation_metric"], rel_tol=1e-6, abs_tol=1e-8
    ):
        raise RuntimeError("Archived model does not reproduce the historical selection metric")
    for side, values in old_metrics.items():
        for metric, value in values.items():
            saved = original["filtered_validation_ranking"][side][metric]
            if not math.isclose(value, saved, rel_tol=1e-6, abs_tol=1e-8):
                raise RuntimeError(f"Archived model does not reproduce historical {side} {metric}")

    result = {
        "dataset": "cn15k",
        "data_manifest_sha256": data.manifest_sha256,
        "historical_checkpoint_sha256": sha256(checkpoint_path),
        "archived_source_snapshot_sha256": sha256(archive_path),
        "archived_model_sha256": hashlib.sha256(old_source).hexdigest(),
        "optimized_model_sha256": sha256(ROOT / "src" / "model.py"),
        "analysis_source_sha256": sha256(Path(__file__)),
        "torch_version": str(torch.__version__),
        "threads": 4,
        "sample_queries_per_direction": len(sample),
        "sample_candidates_per_query": data.num_entities,
        "sample_max_absolute_candidate_score_difference": max_difference,
        "identical_full_query_ndcg": True,
        "full_queries": len(old_queries),
        "identical_full_filtered_ranks": True,
        "filtered_triples": len(data.validation.triples),
        "identical_filtered_metrics": True,
        "selection_distinct_ndcg_at_10": math.fsum(distinct) / len(distinct),
        "filtered_metrics": old_metrics,
        "timings": timings,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(f"Saved benchmark to {args.output}", flush=True)


if __name__ == "__main__":
    main()
