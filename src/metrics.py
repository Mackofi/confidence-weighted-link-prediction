"""Validation metrics for the week-four experimental protocol."""

from __future__ import annotations

import math
from collections import defaultdict

import torch
from pykeen.evaluation import RankBasedEvaluator

from src.model import BaselineModel


def graded_ndcg(
    scores: torch.Tensor, target_ids: list[int], gains: list[float], cutoff: int = 10
) -> float:
    if scores.ndim != 1 or cutoff <= 0 or not target_ids or len(target_ids) != len(gains):
        raise ValueError("Expected one score vector and equally sized, nonempty targets and gains")
    if len(set(target_ids)) != len(target_ids) or any(t < 0 or t >= len(scores) for t in target_ids):
        raise ValueError("Target IDs must be unique and within the candidate set")
    if any(not math.isfinite(gain) or not 0 <= gain <= 1 for gain in gains):
        raise ValueError("Gains must be finite and in [0, 1]")
    if torch.isnan(scores).any() or torch.isposinf(scores).any():
        raise ValueError("Candidate scores must be finite or masked with negative infinity")

    targets = torch.tensor(target_ids, dtype=torch.long, device=scores.device)
    target_scores = scores[targets]
    if not torch.isfinite(target_scores).all():
        raise ValueError("A target is masked or has a non-finite score")
    greater = (scores.unsqueeze(0) > target_scores.unsqueeze(1)).sum(dim=1)
    tied = (scores.unsqueeze(0) == target_scores.unsqueeze(1)).sum(dim=1)

    length = min(cutoff, len(scores))
    discounts = 1.0 / torch.log2(torch.arange(2, length + 2, dtype=torch.float64, device=scores.device))
    prefix = torch.cat((torch.zeros(1, dtype=torch.float64, device=scores.device), discounts.cumsum(0)))
    start = greater.clamp(max=length)
    end = (greater + tied).clamp(max=length)
    gain_tensor = torch.tensor(gains, dtype=torch.float64, device=scores.device)
    dcg = (gain_tensor * (prefix[end] - prefix[start]) / tied).sum()
    ideal = (torch.sort(gain_tensor, descending=True).values[:length] * discounts[:len(gains)]).sum()
    if ideal <= 0:
        raise ValueError("nDCG is undefined when all observed gains are zero")
    return float((dcg / ideal).item())


def confidence_ranking(
    model: BaselineModel,
    training: torch.Tensor,
    validation: torch.Tensor,
    confidence: torch.Tensor,
    batch_size: int = 128,
) -> dict:
    if len(validation) != len(confidence) or batch_size <= 0:
        raise ValueError("Validation confidence must align with triples and batch size must be positive")
    train_tails: dict[tuple[int, int], list[int]] = defaultdict(list)
    for head, relation, tail in training.tolist():
        train_tails[(head, relation)].append(tail)
    groups: dict[tuple[int, int], list[tuple[int, float]]] = defaultdict(list)
    for (head, relation, tail), score in zip(validation.tolist(), confidence.tolist(), strict=True):
        groups[(head, relation)].append((tail, score))

    all_values = []
    distinct_values = []
    queries = sorted(groups)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(queries), batch_size):
            batch = queries[start:start + batch_size]
            scores = model.score_t(torch.tensor(batch, dtype=torch.long), slice_size=1024)
            for index, query in enumerate(batch):
                targets, gains = zip(*groups[query], strict=True)
                blocked = train_tails.get(query, [])
                if set(targets) & set(blocked):
                    raise ValueError(f"Validation targets overlap training for query {query}")
                if blocked:
                    scores[index, blocked] = -torch.inf
                value = graded_ndcg(scores[index], list(targets), list(gains))
                all_values.append(value)
                if len(set(gains)) > 1:
                    distinct_values.append(value)
    if not all_values or not distinct_values:
        raise ValueError("Validation has no queries with at least two distinct confidence values")
    return {
        "all_queries": len(all_values),
        "all_ndcg_at_10": math.fsum(all_values) / len(all_values),
        "distinct_confidence_queries": len(distinct_values),
        "distinct_confidence_ndcg_at_10": math.fsum(distinct_values) / len(distinct_values),
    }


def filtered_ranking(
    model: BaselineModel,
    training: torch.Tensor,
    validation: torch.Tensor,
    batch_size: int = 128,
) -> dict:
    evaluator = RankBasedEvaluator(filtered=True)
    result = evaluator.evaluate(
        model=model,
        mapped_triples=validation,
        additional_filter_triples=training,
        batch_size=batch_size,
        slice_size=512,
        use_tqdm=False,
    )
    return {
        side: {
            "mrr": float(result.get_metric(f"{side}.realistic.mean_reciprocal_rank")),
            "hits_at_1": float(result.get_metric(f"{side}.realistic.hits_at_1")),
            "hits_at_3": float(result.get_metric(f"{side}.realistic.hits_at_3")),
            "hits_at_10": float(result.get_metric(f"{side}.realistic.hits_at_10")),
            "triples": len(validation),
            "ranks": len(validation) * (2 if side == "both" else 1),
        }
        for side in ("head", "tail", "both")
    }
