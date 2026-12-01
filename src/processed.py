"""Load and verify only the processed splits needed for training."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class ProcessedSplit:
    triples: torch.Tensor
    confidence: torch.Tensor | None


@dataclass
class TrainingData:
    train: ProcessedSplit
    validation: ProcessedSplit
    dataset: str
    num_entities: int
    num_relations: int
    manifest_sha256: str


def load_training_data(directory: Path) -> TrainingData:
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    num_entities = manifest["num_entities"]
    num_relations = manifest["num_relations"]
    if not isinstance(num_entities, int) or not isinstance(num_relations, int):
        raise ValueError("Manifest entity and relation counts must be integers")
    if num_entities <= 0 or num_relations <= 0:
        raise ValueError("Manifest entity and relation counts must be positive")

    def checked_file(filename: str) -> bytes:
        path = directory / filename
        content = path.read_bytes()
        actual = hashlib.sha256(content).hexdigest()
        expected = manifest["processed_sha256"][filename]
        if actual != expected:
            raise ValueError(f"{path}: SHA-256 mismatch: {actual} != {expected}")
        return content

    checked_file("entities.tsv")
    checked_file("relations.tsv")

    def read_split(name: str) -> ProcessedSplit:
        content = checked_file(f"{name}.tsv").decode("utf-8")
        reader = csv.reader(io.StringIO(content, newline=""), delimiter="\t")
        if next(reader, None) != ["head", "relation", "tail", "confidence"]:
            raise ValueError(f"{name}: unexpected header")
        triples = []
        confidences = []
        for line, row in enumerate(reader, start=2):
            if len(row) != 4:
                raise ValueError(f"{name}:{line}: expected four columns")
            try:
                head, relation, tail = (int(value) for value in row[:3])
            except ValueError as error:
                raise ValueError(f"{name}:{line}: invalid integer ID") from error
            if not (0 <= head < num_entities and 0 <= tail < num_entities):
                raise ValueError(f"{name}:{line}: entity ID outside the training vocabulary")
            if not 0 <= relation < num_relations:
                raise ValueError(f"{name}:{line}: relation ID outside the training vocabulary")
            if manifest["has_confidence"]:
                try:
                    confidence = float(row[3])
                except ValueError as error:
                    raise ValueError(f"{name}:{line}: invalid confidence") from error
                if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                    raise ValueError(f"{name}:{line}: confidence must be finite and in [0, 1]")
                confidences.append(confidence)
            elif row[3]:
                raise ValueError(f"{name}:{line}: unexpected confidence for binary dataset")
            triples.append((head, relation, tail))
        if len(triples) != manifest["prepared_triples"][name]:
            raise ValueError(f"{name}: row count does not match manifest")
        if len(set(triples)) != len(triples):
            raise ValueError(f"{name}: duplicate processed triples")
        return ProcessedSplit(
            triples=torch.tensor(triples, dtype=torch.long).reshape(-1, 3),
            confidence=torch.tensor(confidences, dtype=torch.float64) if manifest["has_confidence"] else None,
        )

    train = read_split("train")
    validation = read_split("validation_select")
    if not len(train.triples) or not len(validation.triples):
        raise ValueError("Training and validation selection splits must both be nonempty")
    if set(map(tuple, train.triples.tolist())) & set(map(tuple, validation.triples.tolist())):
        raise ValueError("Training and validation selection triples overlap")
    return TrainingData(
        train=train,
        validation=validation,
        dataset=manifest["dataset"],
        num_entities=num_entities,
        num_relations=num_relations,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
    )
