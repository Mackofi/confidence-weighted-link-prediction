"""Transductive DistMult and TransE baselines with a shared global bias."""

from __future__ import annotations

import torch
from pykeen.models import DistMult, TransE
from pykeen.nn.representation import Representation
from pykeen.triples import CoreTriplesFactory
from pykeen.typing import InductiveMode


def _checked_candidate_scores(scores: torch.Tensor) -> torch.Tensor:
    if not torch.isfinite(scores).all():
        raise RuntimeError("Model produced non-finite candidate scores")
    return scores


class DistMultWithBias(DistMult):
    def __init__(self, factory: CoreTriplesFactory, embedding_dim: int, seed: int) -> None:
        super().__init__(
            triples_factory=factory,
            embedding_dim=embedding_dim,
            entity_constrainer=None,
            regularizer=None,
            random_seed=seed,
        )
        self.bias = torch.nn.Parameter(torch.zeros(()))

    def score_hrt(
        self, hrt_batch: torch.Tensor, *, mode: InductiveMode | None = None
    ) -> torch.Tensor:
        if mode is not None:
            raise ValueError("This baseline supports only transductive evaluation")
        return super().score_hrt(hrt_batch, mode=mode) + self.bias

    def _candidate_scores(
        self,
        query: torch.Tensor,
        representation: Representation,
        candidates: torch.Tensor | None,
        total: int,
        slice_size: int | None,
    ) -> torch.Tensor:
        if slice_size is not None:
            if slice_size <= 0:
                raise ValueError("slice_size must be positive")
            indices = (
                torch.arange(total, device=query.device) if candidates is None else candidates
            )
            chunks = indices.split(slice_size, dim=-1)
            return torch.cat(
                [
                    self._candidate_scores(query, representation, chunk, total, None)
                    for chunk in chunks
                ],
                dim=-1,
            )
        embeddings = representation(indices=candidates)
        if candidates is None or candidates.ndim == 1:
            return query @ embeddings.transpose(0, 1)
        if candidates.ndim == 2 and candidates.shape[0] == query.shape[0]:
            return (query.unsqueeze(1) * embeddings).sum(dim=-1)
        raise ValueError("Candidate IDs must be a shared vector or a matrix with one row per query")

    def score_t(
        self,
        hr_batch: torch.Tensor,
        *,
        slice_size: int | None = None,
        mode: InductiveMode | None = None,
        tails: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mode is not None:
            raise ValueError("This baseline supports only transductive evaluation")
        entity = self.entity_representations[0]
        relation = self.relation_representations[0]
        query = entity(indices=hr_batch[:, 0]) * relation(indices=hr_batch[:, 1])
        return _checked_candidate_scores(
            self._candidate_scores(query, entity, tails, self.num_entities, slice_size) + self.bias
        )

    def score_h(
        self,
        rt_batch: torch.Tensor,
        *,
        slice_size: int | None = None,
        mode: InductiveMode | None = None,
        heads: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mode is not None:
            raise ValueError("This baseline supports only transductive evaluation")
        entity = self.entity_representations[0]
        relation = self.relation_representations[0]
        query = relation(indices=rt_batch[:, 0]) * entity(indices=rt_batch[:, 1])
        return _checked_candidate_scores(
            self._candidate_scores(query, entity, heads, self.num_entities, slice_size) + self.bias
        )

    def score_r(
        self,
        ht_batch: torch.Tensor,
        *,
        slice_size: int | None = None,
        mode: InductiveMode | None = None,
        relations: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mode is not None:
            raise ValueError("This baseline supports only transductive evaluation")
        entity = self.entity_representations[0]
        relation = self.relation_representations[0]
        query = entity(indices=ht_batch[:, 0]) * entity(indices=ht_batch[:, 1])
        return _checked_candidate_scores(
            self._candidate_scores(query, relation, relations, self.num_relations, slice_size) + self.bias
        )


class TransEWithBias(TransE):
    def __init__(
        self, factory: CoreTriplesFactory, embedding_dim: int, seed: int
    ) -> None:
        super().__init__(
            triples_factory=factory,
            embedding_dim=embedding_dim,
            scoring_fct_norm=1,
            power_norm=False,
            random_seed=seed,
        )
        self.bias = torch.nn.Parameter(torch.zeros(()))

    def score_hrt(
        self, hrt_batch: torch.Tensor, *, mode: InductiveMode | None = None
    ) -> torch.Tensor:
        if mode is not None:
            raise ValueError("This baseline supports only transductive evaluation")
        return super().score_hrt(hrt_batch, mode=mode) + self.bias

    def _candidate_scores(
        self,
        query: torch.Tensor,
        representation: Representation,
        candidates: torch.Tensor | None,
        total: int,
        slice_size: int | None,
    ) -> torch.Tensor:
        if slice_size is not None and slice_size <= 0:
            raise ValueError("slice_size must be positive")
        indices = (
            torch.arange(total, device=query.device) if candidates is None else candidates
        )
        chunk_size = slice_size or min(total, 1024)
        fast_cpu = query.device.type == "cpu" and query.dtype in (torch.float32, torch.float64)
        if indices.ndim == 1:
            shared = True
        elif indices.ndim == 2 and indices.shape[0] == query.shape[0]:
            shared = False
        else:
            raise ValueError("Candidate IDs must be a shared vector or a matrix with one row per query")
        chunks = []
        for chunk in indices.split(chunk_size, dim=-1):
            embeddings = representation(indices=chunk)
            if fast_cpu and query.dtype == embeddings.dtype:
                scores = (
                    -torch.cdist(query, embeddings, p=1)
                    if shared
                    else -torch.cdist(query.unsqueeze(1), embeddings, p=1).squeeze(1)
                )
            else:
                if shared:
                    embeddings = embeddings.unsqueeze(0)
                scores = -torch.linalg.vector_norm(query.unsqueeze(1) - embeddings, ord=1, dim=-1)
            chunks.append(scores)
        return torch.cat(chunks, dim=-1)

    def score_t(
        self,
        hr_batch: torch.Tensor,
        *,
        slice_size: int | None = None,
        mode: InductiveMode | None = None,
        tails: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mode is not None:
            raise ValueError("This baseline supports only transductive evaluation")
        entity = self.entity_representations[0]
        relation = self.relation_representations[0]
        query = entity(indices=hr_batch[:, 0]) + relation(indices=hr_batch[:, 1])
        return _checked_candidate_scores(
            self._candidate_scores(query, entity, tails, self.num_entities, slice_size) + self.bias
        )

    def score_h(
        self,
        rt_batch: torch.Tensor,
        *,
        slice_size: int | None = None,
        mode: InductiveMode | None = None,
        heads: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mode is not None:
            raise ValueError("This baseline supports only transductive evaluation")
        entity = self.entity_representations[0]
        relation = self.relation_representations[0]
        query = entity(indices=rt_batch[:, 1]) - relation(indices=rt_batch[:, 0])
        return _checked_candidate_scores(
            self._candidate_scores(query, entity, heads, self.num_entities, slice_size) + self.bias
        )

    def score_r(
        self,
        ht_batch: torch.Tensor,
        *,
        slice_size: int | None = None,
        mode: InductiveMode | None = None,
        relations: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mode is not None:
            raise ValueError("This baseline supports only transductive evaluation")
        entity = self.entity_representations[0]
        relation = self.relation_representations[0]
        query = entity(indices=ht_batch[:, 1]) - entity(indices=ht_batch[:, 0])
        return _checked_candidate_scores(
            self._candidate_scores(query, relation, relations, self.num_relations, slice_size) + self.bias
        )


BaselineModel = DistMultWithBias | TransEWithBias


def create_baseline_model(
    name: str, factory: CoreTriplesFactory, embedding_dim: int, seed: int
) -> BaselineModel:
    if name == "distmult":
        return DistMultWithBias(factory, embedding_dim=embedding_dim, seed=seed)
    if name == "transe":
        return TransEWithBias(factory, embedding_dim=embedding_dim, seed=seed)
    raise ValueError(f"Unknown baseline model: {name}")
