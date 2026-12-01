"""Download pinned benchmarks and prepare disjoint, transductive splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

from research.week04_benchmark_audit import (
    DATASETS,
    Split,
    Triple,
    fetch_pinned_split,
    parse_pinned_split,
)

MappedRecord = tuple[int, int, int, float | None]

EXPECTED_UNIQUE = {
    "cn15k": (193274, 15025, 17077),
    "fb15k237": (272115, 17535, 20466),
}


@dataclass
class PreparedDataset:
    entities: list[str]
    relations: list[str]
    splits: dict[str, list[MappedRecord]]
    stats: dict
    has_confidence: bool


def validation_partition(head: str, relation: str) -> str:
    digest = hashlib.sha256(f"42\t{head}\t{relation}".encode("utf-8")).digest()
    return "validation_select" if digest[0] < 128 else "validation_calibration"


def prepare_splits(splits: dict[str, Split]) -> PreparedDataset:
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("Expected exactly train, validation, and test splits")
    confidence_modes = {split.has_confidence for split in splits.values()}
    if len(confidence_modes) != 1:
        raise ValueError("All splits must use the same confidence format")
    has_confidence = confidence_modes.pop()

    keys = {name: set(split.triples) for name, split in splits.items()}
    train = keys["train"]
    validation = keys["validation"] - train
    test = keys["test"] - train - keys["validation"]
    if not train:
        raise ValueError("Training set is empty")
    if train & validation or train & test or validation & test:
        raise ValueError("Prepared splits are not disjoint")

    entities = sorted({entity for head, _, tail in train for entity in (head, tail)})
    relations = sorted({relation for _, relation, _ in train})
    entity_to_id = {entity: index for index, entity in enumerate(entities)}
    relation_to_id = {relation: index for index, relation in enumerate(relations)}

    def is_seen(triple: Triple) -> bool:
        head, relation, tail = triple
        return head in entity_to_id and tail in entity_to_id and relation in relation_to_id

    seen_validation = {triple for triple in validation if is_seen(triple)}
    seen_test = {triple for triple in test if is_seen(triple)}
    chosen: dict[str, set[Triple]] = {
        "train": train,
        "validation_select": set(),
        "validation_calibration": set(),
        "test": seen_test,
    }
    for head, relation, tail in seen_validation:
        name = validation_partition(head, relation) if has_confidence else "validation_select"
        chosen[name].add((head, relation, tail))

    source_name = {
        "train": "train",
        "validation_select": "validation",
        "validation_calibration": "validation",
        "test": "test",
    }
    mapped_splits: dict[str, list[MappedRecord]] = {}
    for name, triples in chosen.items():
        records: list[MappedRecord] = []
        source = splits[source_name[name]]
        for head, relation, tail in sorted(triples):
            scores = source.triples[(head, relation, tail)]
            confidence = math.fsum(scores) / len(scores) if has_confidence else None
            records.append(
                (entity_to_id[head], relation_to_id[relation], entity_to_id[tail], confidence)
            )
        mapped_splits[name] = records

    return PreparedDataset(
        entities=entities,
        relations=relations,
        splits=mapped_splits,
        has_confidence=has_confidence,
        stats={
            "input_rows": {name: split.row_count for name, split in splits.items()},
            "input_unique_triples": {name: len(triples) for name, triples in keys.items()},
            "deduplicated_before_oov": {
                "train": len(train),
                "validation": len(validation),
                "test": len(test),
            },
            "removed_for_train_coverage": {
                "validation": len(validation) - len(seen_validation),
                "test": len(test) - len(seen_test),
            },
            "prepared_triples": {name: len(records) for name, records in mapped_splits.items()},
            "num_entities": len(entities),
            "num_relations": len(relations),
        },
    )


def _tsv(rows: list[tuple]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def write_prepared(name: str, data: PreparedDataset, output_dir: Path) -> dict:
    files = {
        "entities.tsv": _tsv([("id", "label"), *enumerate(data.entities)]),
        "relations.tsv": _tsv([("id", "label"), *enumerate(data.relations)]),
    }
    for split_name, records in data.splits.items():
        rows = [("head", "relation", "tail", "confidence")]
        rows.extend(
            (head, relation, tail, "" if confidence is None else format(confidence, ".17g"))
            for head, relation, tail, confidence in records
        )
        files[f"{split_name}.tsv"] = _tsv(rows)

    manifest = {
        "dataset": name,
        "source_revision": DATASETS[name]["revision"],
        "source_sha256": {
            split: details[1] for split, details in DATASETS[name]["files"].items()
        },
        "has_confidence": data.has_confidence,
        "validation_partition": (
            "sha256(utf8('42\\t' + head + '\\t' + relation))[0] < 128"
            if data.has_confidence
            else "all supported validation triples in validation_select"
        ),
        **data.stats,
        "processed_sha256": {
            filename: hashlib.sha256(content).hexdigest() for filename, content in files.items()
        },
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in files.items():
        path = output_dir / filename
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Refusing to overwrite differing processed file: {path}")
    for filename, content in files.items():
        path = output_dir / filename
        if not path.exists():
            with path.open("xb") as file:
                file.write(content)
    return manifest


def load_source_splits(name: str, raw_dir: Path) -> dict[str, Split]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split_name, (filename, _) in DATASETS[name]["files"].items():
        path = raw_dir / filename
        if path.exists():
            raw = path.read_bytes()
            split = parse_pinned_split(name, split_name, raw, str(path))
        else:
            raw, split = fetch_pinned_split(name, split_name)
            with path.open("xb") as file:
                file.write(raw)
        splits[split_name] = split
    return splits


def prepare_dataset(name: str, data_dir: Path) -> dict:
    splits = load_source_splits(name, data_dir / "raw" / name)
    prepared = prepare_splits(splits)
    actual = prepared.stats["deduplicated_before_oov"]
    counts = tuple(actual[split] for split in ("train", "validation", "test"))
    if counts != EXPECTED_UNIQUE[name]:
        raise ValueError(f"{name}: unexpected disjoint counts {counts}; expected {EXPECTED_UNIQUE[name]}")
    return write_prepared(name, prepared, data_dir / "processed" / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    names = DATASETS if args.dataset == "all" else (args.dataset,)
    print(json.dumps({name: prepare_dataset(name, args.data_dir) for name in names}, indent=2))


if __name__ == "__main__":
    main()
