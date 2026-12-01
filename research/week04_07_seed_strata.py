"""Post hoc validation-only structural comparison for the additional pilot seeds."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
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
    sha256,
    subgroup_metrics,
)
from src.model import create_baseline_model
from src.processed import load_training_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "week07_review_seed_strata.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    torch.set_num_threads(4)
    data = load_training_data(DATA_DIR)
    groups = edge_strata(data.train.triples, data.validation.triples)
    factory = CoreTriplesFactory(
        mapped_triples=data.train.triples,
        num_entities=data.num_entities,
        num_relations=data.num_relations,
        create_inverse_triples=False,
    )
    runs = {}
    for seed in (43, 44):
        pair = {}
        configs = []
        for weighting in ("uniform", "confidence"):
            directory = ROOT / "results" / f"week07_review_cn15k_distmult_{weighting}_gpu_seed{seed}_e20"
            result_path = directory / "result.json"
            result = json.loads(result_path.read_text(encoding="utf-8"))
            config = result["config"]
            if (
                result["dataset"] != "cn15k"
                or result["model"] != "distmult"
                or result["data_manifest_sha256"] != data.manifest_sha256
                or config["seed"] != seed
                or config["weighting"] != weighting
                or config["epochs"] != 20
            ):
                raise ValueError(f"{directory}: unexpected pilot metadata")
            checkpoint_path = directory / "checkpoint.pt"
            archive_path = directory / "source_snapshot.zip"
            if sha256(checkpoint_path) != result["checkpoint_sha256"]:
                raise ValueError(f"{directory}: checkpoint SHA-256 mismatch")
            if sha256(archive_path) != result["source_snapshot_sha256"]:
                raise ValueError(f"{directory}: source archive SHA-256 mismatch")
            with ZipFile(archive_path) as archive:
                if set(archive.namelist()) != set(result["source_sha256"]):
                    raise ValueError(f"{directory}: source archive entries do not match")
                for name, digest in result["source_sha256"].items():
                    if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                        raise ValueError(f"{directory}: source hash mismatch for {name}")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if checkpoint["config"] != config or checkpoint["data_manifest_sha256"] != data.manifest_sha256:
                raise ValueError(f"{directory}: checkpoint metadata mismatch")
            model = create_baseline_model("distmult", factory, config["embedding_dim"], seed)
            model.load_state_dict(checkpoint["model_state_dict"])
            ranking, ranks = capture_filtered_ranks(model, data)
            for side, metrics in ranking.items():
                for metric, actual in metrics.items():
                    assert_close(
                        actual, result["filtered_validation_ranking"][side][metric],
                        f"seed {seed} {weighting} {side} {metric}",
                    )
            total = subgroup_metrics(sum(groups.values(), []), ranks)
            for side, metrics in ranking.items():
                for metric, actual in metrics.items():
                    assert_close(total[side][metric], actual, f"seed {seed} captured {side} {metric}")
            pair[weighting] = {
                "result_sha256": sha256(result_path),
                "checkpoint_sha256": sha256(checkpoint_path),
                "source_snapshot_sha256": sha256(archive_path),
                "best_epoch": result["best_epoch"],
                "filtered_validation_ranking": ranking,
                "edge_strata": {name: subgroup_metrics(groups[name], ranks) for name in STRATA},
            }
            configs.append({key: value for key, value in config.items() if key != "weighting"})
            print(f"Reproduced seed {seed} {weighting}: MRR={ranking['both']['mrr']:.8f}", flush=True)
        if configs[0] != configs[1]:
            raise ValueError(f"Seed {seed}: paired configurations differ beyond weighting")
        runs[str(seed)] = pair
    output = {
        "status": "post_hoc_exploratory_validation_selection_only",
        "data_manifest_sha256": data.manifest_sha256,
        "analysis_source_sha256": sha256(Path(__file__)),
        "shared_diagnostic_source_sha256": sha256(ROOT / "research" / "week04_07_validation_diagnostics.py"),
        "evaluation_source_sha256": {
            name: sha256(ROOT / "src" / name) for name in ("model.py", "metrics.py", "processed.py")
        },
        "environment": {
            "torch": str(torch.__version__),
            "pykeen": importlib.metadata.version("pykeen"),
            "device": "cpu",
            "threads": 4,
        },
        "runs": runs,
        "limitations": [
            "Subgroup analysis of these seeds was chosen after seeing the seed-42 subgroup results.",
            "Validation also selected the checkpoints; subgroup differences are not causal or test-set effects.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(output, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Saved post hoc validation-only diagnostics to {args.output}", flush=True)


if __name__ == "__main__":
    main()
