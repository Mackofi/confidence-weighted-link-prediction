"""Audit the published CN15K and FB15k-237 splits without modifying them."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass

Triple = tuple[str, str, str]

DATASETS = {
    "cn15k": {
        "revision": "ab44271a7dfd7ada79962f0d1c34d9bd6a8d1e80",
        "base_url": (
            "https://raw.githubusercontent.com/stasl0217/UKGE/"
            "ab44271a7dfd7ada79962f0d1c34d9bd6a8d1e80/data/cn15k/"
        ),
        "has_confidence": True,
        "files": {
            "train": ("train.tsv", "7a25302bb228405cbfccfdc7d2d7d67a4221cd330d15fdaf35e34e52ca235839"),
            "validation": ("val.tsv", "a2852dea79f1c6272bc728cb45ba0166e0454e1f45b51c6cc41a5effb7b81fcd"),
            "test": ("test.tsv", "a8c5e6e757b442b4f60ffee590a952ec3596c68663280971276ed0098a430aa3"),
        },
    },
    "fb15k237": {
        "revision": "617062aaedf53bf4d6b44450a580a96dc30e0632",
        "base_url": (
            "https://raw.githubusercontent.com/DeepGraphLearning/KnowledgeGraphEmbedding/"
            "617062aaedf53bf4d6b44450a580a96dc30e0632/data/FB15k-237/"
        ),
        "has_confidence": False,
        "files": {
            "train": ("train.txt", "6e4c2782169af21e9743f3b1d200886f5d595bf6bc504ec1351720949c5cdfae"),
            "validation": ("valid.txt", "cf6309010852f6a8d47a45df830a426415d1ee6f7a3970a8376ff1fb81db4a5c"),
            "test": ("test.txt", "5711cf41623ceb4eacc50eb6108a3ca6565c7492e3caaf82a3e355cc660d1574"),
        },
    },
}


@dataclass
class Split:
    triples: dict[Triple, list[float]]
    row_count: int
    sha256: str
    has_confidence: bool


def parse_split(raw: bytes, has_confidence: bool, source: str) -> Split:
    triples: dict[Triple, list[float]] = {}
    row_count = 0
    expected_columns = 4 if has_confidence else 3
    reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), delimiter="\t")
    for row_count, row in enumerate(reader, start=1):
        if len(row) != expected_columns or not all(row[:3]):
            raise ValueError(f"{source}:{row_count}: expected {expected_columns} nonempty fields")
        key = (row[0], row[1], row[2])
        values = triples.setdefault(key, [])
        if has_confidence:
            try:
                confidence = float(row[3])
            except ValueError as error:
                raise ValueError(
                    f"{source}:{row_count}: confidence must be a finite number in [0, 1]"
                ) from error
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError(f"{source}:{row_count}: confidence must be finite and in [0, 1]")
            values.append(confidence)
    if not row_count:
        raise ValueError(f"{source}: empty split")
    return Split(
        triples=triples,
        row_count=row_count,
        sha256=hashlib.sha256(raw).hexdigest(),
        has_confidence=has_confidence,
    )


def _entities(triples: set[Triple]) -> set[str]:
    return {entity for head, _, tail in triples for entity in (head, tail)}


def _relations(triples: set[Triple]) -> set[str]:
    return {relation for _, relation, _ in triples}


def audit_splits(splits: dict[str, Split]) -> dict:
    keys = {name: set(split.triples) for name, split in splits.items()}
    train = keys["train"]
    validation = keys["validation"] - train
    test = keys["test"] - train - keys["validation"]
    train_entities = _entities(train)
    train_relations = _relations(train)
    reversed_train = {(tail, relation, head) for head, relation, tail in train if head != tail}

    split_results = {}
    for name, split in splits.items():
        confidences = [score for values in split.triples.values() for score in values]
        split_results[name] = {
            "sha256": split.sha256,
            "rows": split.row_count,
            "unique_triples": len(keys[name]),
            "duplicate_rows": split.row_count - len(keys[name]),
            "triples_with_conflicting_confidences": sum(
                len(set(values)) > 1 for values in split.triples.values()
            ),
            "entities": len(_entities(keys[name])),
            "relations": len(_relations(keys[name])),
            "confidence_min": min(confidences) if confidences else None,
            "confidence_max": max(confidences) if confidences else None,
        }

    overlaps = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        shared = keys[left] & keys[right]
        overlaps[f"{left}_{right}"] = {
            "unique_triples": len(shared),
            "different_confidence_sets": sum(
                set(splits[left].triples[key]) != set(splits[right].triples[key])
                for key in shared
            ),
        }

    clean_results = {}
    for name, clean in (("validation", validation), ("test", test)):
        query_counts = Counter((head, relation) for head, relation, _ in clean)
        multi_queries = [count for count in query_counts.values() if count > 1]
        query_confidences: dict[tuple[str, str], set[float]] = defaultdict(set)
        for head, relation, tail in clean:
            values = splits[name].triples[(head, relation, tail)]
            if values:
                query_confidences[(head, relation)].add(sum(values) / len(values))
        clean_results[name] = {
            "unique_triples": len(clean),
            "unseen_train_entities_in_original_split": len(_entities(keys[name]) - train_entities),
            "unseen_train_relations_in_original_split": len(_relations(keys[name]) - train_relations),
            "clean_triples_with_unseen_train_entity": sum(
                head not in train_entities or tail not in train_entities
                for head, _, tail in clean
            ),
            "novel_triples_with_same_relation_reverse_in_train": len(clean & reversed_train),
            "tail_queries": len(query_counts),
            "tail_queries_with_multiple_targets": len(multi_queries),
            "targets_in_multi_target_queries": sum(multi_queries),
            "tail_queries_with_distinct_confidences": (
                sum(len(values) > 1 for values in query_confidences.values())
                if splits[name].has_confidence
                else None
            ),
        }

    return {
        "splits": split_results,
        "overlaps": overlaps,
        "train_priority": {"train_unique_triples": len(train), **clean_results},
        "all_entities": len(set.union(*(_entities(k) for k in keys.values()))),
        "all_relations": len(set.union(*(_relations(k) for k in keys.values()))),
    }


def parse_pinned_split(name: str, split_name: str, raw: bytes, source: str) -> Split:
    spec = DATASETS[name]
    expected_hash = spec["files"][split_name][1]
    split = parse_split(raw, spec["has_confidence"], source)
    if split.sha256 != expected_hash:
        raise ValueError(f"{source}: SHA-256 mismatch: {split.sha256} != {expected_hash}")
    return split


def fetch_pinned_split(name: str, split_name: str) -> tuple[bytes, Split]:
    spec = DATASETS[name]
    filename = spec["files"][split_name][0]
    url = spec["base_url"] + filename
    with urllib.request.urlopen(url, timeout=90) as response:
        raw = response.read()
    return raw, parse_pinned_split(name, split_name, raw, url)


def audit_dataset(name: str) -> dict:
    spec = DATASETS[name]
    splits = {
        split_name: fetch_pinned_split(name, split_name)[1]
        for split_name in spec["files"]
    }
    return {"revision": spec["revision"], **audit_splits(splits)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *DATASETS), default="all")
    args = parser.parse_args()
    names = DATASETS if args.dataset == "all" else (args.dataset,)
    print(json.dumps({name: audit_dataset(name) for name in names}, indent=2))


if __name__ == "__main__":
    main()
