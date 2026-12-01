"""Run the preregistered week-eleven training matrix without using test data."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from research.week10_lr_selection import DATASETS, ROOT, SOURCE_HASHES


WEEK10_SHA256 = "d04b07ade270fb607d21f5c07f3cdbdeac4aeb11050cc5c3ee8d4dfa5fb69b93"
PLAN_SHA256 = "c26619137183bef6374156cbe2ef27d2c8897e5d21dd0107514cf8f5fc15c5dc"
RATES = {
    ("cn15k", "distmult"): 0.001,
    ("cn15k", "transe"): 0.003,
    ("fb15k237", "distmult"): 0.001,
    ("fb15k237", "transe"): 0.001,
}
VARIANTS = {
    "d0": ("distmult", "uniform", "classification"),
    "d1": ("distmult", "confidence", "classification"),
    "d2": ("distmult", "relation_permuted", "classification"),
    "d2s": ("distmult", "relation_loop_permuted", "classification"),
    "d3": ("distmult", "uniform", "confidence_regression"),
    "t0": ("transe", "uniform", "classification"),
    "t1": ("transe", "confidence", "classification"),
}
SEEDS = (42, 43, 44)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs() -> None:
    if digest(ROOT / "research" / "week11_preregistration.md") != PLAN_SHA256:
        raise ValueError("Week-eleven preregistration changed")
    selection = ROOT / "results" / "week10_learning_rate_selection.json"
    if digest(selection) != WEEK10_SHA256:
        raise ValueError("Week-ten selection summary changed")
    saved = json.loads(selection.read_text(encoding="utf-8"))
    for (dataset, model), rate in RATES.items():
        if saved["selected_learning_rates"][f"{dataset}_{model}"]["learning_rate"] != rate:
            raise ValueError(f"{dataset}/{model}: selected learning rate differs")
    for dataset, expected in DATASETS.items():
        if digest(ROOT / "data" / "processed" / dataset / "manifest.json") != expected:
            raise ValueError(f"{dataset}: processed-data manifest changed")
    for name, expected in SOURCE_HASHES.items():
        if digest(ROOT / "src" / name) != expected:
            raise ValueError(f"Training source changed: {name}")


def specs() -> list[tuple[str, str, int]]:
    runs = [
        ("cn15k", variant, seed)
        for variant in VARIANTS
        for seed in SEEDS
        if not (variant in {"d0", "t0"} and seed == 42)
    ]
    runs += [
        ("fb15k237", variant, seed)
        for variant in ("d0", "t0")
        for seed in (43, 44)
    ]
    if len(runs) != 23:
        raise RuntimeError("Unexpected week-eleven training matrix")
    return runs


def run_dir(dataset: str, variant: str, seed: int) -> Path:
    return ROOT / "results" / f"week11_{dataset}_{variant}_seed{seed}_e100"


def main() -> None:
    verify_inputs()
    logs = ROOT / "results" / "week11_training_logs"
    logs.mkdir(parents=True, exist_ok=True)
    for dataset, variant, seed in specs():
        verify_inputs()
        model, weighting, objective = VARIANTS[variant]
        output = run_dir(dataset, variant, seed)
        log_path = logs / f"{dataset}_{variant}_seed{seed}.log"
        if output.exists() or log_path.exists():
            raise FileExistsError(f"Refusing to overwrite {output} or {log_path}")
        command = [
            sys.executable, "-u", "-m", "src.train_distmult",
            "--data-dir", str(ROOT / "data" / "processed" / dataset),
            "--model", model, "--weighting", weighting, "--objective", objective,
            "--device", "cuda", "--epochs", "100", "--seed", str(seed),
            "--learning-rate", str(RATES[(dataset, model)]), "--threads", "4",
            "--output-dir", str(output),
        ]
        print(f"Starting {dataset} {variant} seed {seed}: {log_path}", flush=True)
        with log_path.open("x", encoding="utf-8") as log:
            completed = subprocess.run(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        if completed.returncode:
            raise RuntimeError(
                f"{dataset} {variant} seed {seed} failed with {completed.returncode}; see {log_path}"
            )
        if not (output / "result.json").is_file():
            raise RuntimeError(f"Successful process did not save {output / 'result.json'}")
        print(f"Completed {dataset} {variant} seed {seed}", flush=True)
    print("Completed all 23 additional preregistered training runs.", flush=True)


if __name__ == "__main__":
    main()
