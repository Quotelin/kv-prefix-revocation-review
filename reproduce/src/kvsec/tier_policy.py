"""Select a scoped KV tier from verified evidence and explicit cost estimates.

Time inputs are milliseconds. Disk writes are incremental application bytes;
capacity is incremental retained bytes in the candidate's resident medium.
The caller supplies evidence for each security predicate and each cost estimate.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum
from sys import float_info


class Tier(str, Enum):
    RECOMPUTE = "recompute"
    RAM = "ram"
    DISK = "disk"


def _validate_time(name: str, value: float | None) -> None:
    if value is None:
        return
    if type(value) not in (int, float) or not 0 <= value <= float_info.max:
        raise ValueError(f"{name} must be finite and nonnegative or None")


def _validate_bytes(name: str, value: int | None) -> None:
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"{name} must be a nonnegative integer byte count or None")


def _validate_predicate(name: str, value: bool | None, *, optional: bool) -> None:
    if type(value) is not bool and not (optional and value is None):
        expected = "True, False, or None" if optional else "a bool"
        raise ValueError(f"{name} must be {expected}")


@dataclass(frozen=True)
class TierRequest:
    """Hard constraints for one workload. A missing byte budget is unbounded."""

    recompute_ms: float | None
    source_context_available: bool | None = None
    require_private_deletion: bool = False
    require_process_restart: bool = False
    disk_write_budget_bytes: int | None = None
    disk_capacity_budget_bytes: int | None = None
    ram_capacity_budget_bytes: int | None = None
    minimum_savings_ms: float = 0

    def __post_init__(self) -> None:
        _validate_time("recompute_ms", self.recompute_ms)
        _validate_time("minimum_savings_ms", self.minimum_savings_ms)
        if self.minimum_savings_ms is None:
            raise ValueError("minimum_savings_ms must be known")
        _validate_predicate("source_context_available", self.source_context_available, optional=True)
        for name in ("require_private_deletion", "require_process_restart"):
            _validate_predicate(name, getattr(self, name), optional=False)
        for name in ("disk_write_budget_bytes", "disk_capacity_budget_bytes", "ram_capacity_budget_bytes"):
            _validate_bytes(name, getattr(self, name))


@dataclass(frozen=True)
class TierCandidate:
    """Evidence and cost input for RAM or disk.

    None means unknown. A zero publication cost represents a placement with
    no remaining one-time cost. Capacity refers to the resident tier and
    excludes transient staging memory.
    """

    tier: Tier
    scope_authorized: bool | None = None
    independent_private_deletion: bool | None = None
    process_restart_continuity: bool | None = None
    hit_probability: float | None = None
    lookup_ms: float | None = None
    hit_restore_ms: float | None = None
    write_bytes: int | None = None
    capacity_bytes: int | None = None
    publication_ms: float | None = 0
    expected_reuses: float | None = None
    guaranteed_hit: bool = False

    def __post_init__(self) -> None:
        tier = Tier(self.tier)
        if tier == Tier.RECOMPUTE:
            raise ValueError("recompute is derived from the request")
        object.__setattr__(self, "tier", tier)
        for name in ("scope_authorized", "independent_private_deletion", "process_restart_continuity"):
            _validate_predicate(name, getattr(self, name), optional=True)
        _validate_predicate("guaranteed_hit", self.guaranteed_hit, optional=False)
        for name in ("hit_probability", "lookup_ms", "hit_restore_ms", "publication_ms", "expected_reuses"):
            _validate_time(name, getattr(self, name))
        if self.hit_probability is not None and self.hit_probability > 1:
            raise ValueError("hit_probability must be in [0, 1]")
        if self.guaranteed_hit and self.hit_probability != 1:
            raise ValueError("guaranteed_hit requires hit_probability=1")
        for name in ("write_bytes", "capacity_bytes"):
            _validate_bytes(name, getattr(self, name))
        if tier == Tier.RAM and self.write_bytes not in (None, 0):
            raise ValueError("resident RAM candidate must have zero disk writes")


@dataclass(frozen=True)
class TierAssessment:
    tier: Tier
    reasons: tuple[str, ...] = ()
    score_ms: float | None = None
    expected_read_ms: float | None = None
    publication_ms: float | None = None
    expected_reuses: float | None = None
    projected_read_ms: float | None = None
    projected_total_ms: float | None = None
    projected_recompute_ms: float | None = None
    projected_savings_ms: float | None = None
    write_bytes: int | None = None
    capacity_bytes: int | None = None


@dataclass(frozen=True)
class TierDecision:
    tier: Tier | None
    assessments: tuple[TierAssessment, ...]


def _budget_reason(label: str, budget: int | None, usage: int | None) -> str | None:
    if budget is None:
        return None
    if usage is None:
        return f"{label}_unknown"
    return f"{label}_exceeded" if usage > budget else None


def _assess(request: TierRequest, candidate: TierCandidate) -> TierAssessment:
    def outcome(*reasons: str, **costs) -> TierAssessment:
        return TierAssessment(
            candidate.tier, reasons, publication_ms=candidate.publication_ms,
            expected_reuses=candidate.expected_reuses, write_bytes=candidate.write_bytes,
            capacity_bytes=candidate.capacity_bytes, **costs,
        )

    requirements = [(True, candidate.scope_authorized, "scope")]
    requirements.append((request.require_private_deletion, candidate.independent_private_deletion,
                         "private_deletion"))
    requirements.append((request.require_process_restart, candidate.process_restart_continuity,
                         "process_restart_continuity"))
    failed = tuple(
        f"{name}_{'unknown' if evidence is None else 'denied'}"
        for required, evidence, name in requirements if required and evidence is not True
    )
    if failed:
        return outcome(*failed)

    if candidate.tier == Tier.DISK:
        budgets = (
            _budget_reason("disk_writes", request.disk_write_budget_bytes, candidate.write_bytes),
            _budget_reason("disk_capacity", request.disk_capacity_budget_bytes, candidate.capacity_bytes),
        )
    else:
        budgets = (_budget_reason("ram_capacity", request.ram_capacity_budget_bytes, candidate.capacity_bytes),)
    if any(budgets):
        return outcome(*(reason for reason in budgets if reason is not None))

    if request.source_context_available is not True and not candidate.guaranteed_hit:
        return outcome("source_context_unavailable_for_miss")
    probability = candidate.hit_probability
    lookup = candidate.lookup_ms
    restore = candidate.hit_restore_ms
    recompute = request.recompute_ms
    publication = candidate.publication_ms
    reuses = candidate.expected_reuses
    if probability is None or lookup is None or (probability > 0 and restore is None):
        return outcome("read_cost_unknown")
    if probability < 1 and recompute is None:
        return outcome("recompute_cost_unknown_for_miss")
    if publication is None:
        return outcome("publication_cost_unknown")
    if reuses == 0:
        return outcome("no_reuse_opportunities")
    if publication > 0 and reuses is None:
        return outcome("publication_amortization_unknown")

    expected_read = float(lookup) + probability * (restore or 0) + (1 - probability) * (recompute or 0)
    score = expected_read + (publication / reuses if reuses is not None else 0)
    costs = {"score_ms": score, "expected_read_ms": expected_read}
    if reuses is not None:
        projected_read = expected_read * reuses
        projected_total = projected_read + publication
        projected_recompute = float(recompute) * reuses if recompute is not None else None
        costs.update(
            projected_read_ms=projected_read, projected_total_ms=projected_total,
            projected_recompute_ms=projected_recompute,
            projected_savings_ms=(
                projected_recompute - projected_total if projected_recompute is not None else None
            ),
        )
    if any(value is not None and not math.isfinite(value) for value in costs.values()):
        return outcome("cost_overflow")
    return outcome(**costs)


def _assess_recompute(request: TierRequest) -> TierAssessment:
    if request.require_process_restart:
        return TierAssessment(Tier.RECOMPUTE, ("process_restart_continuity_required",))
    if request.source_context_available is not True:
        return TierAssessment(Tier.RECOMPUTE, ("source_context_unavailable",))
    if request.recompute_ms is None:
        return TierAssessment(Tier.RECOMPUTE, ("recompute_cost_unknown",))
    return TierAssessment(Tier.RECOMPUTE, score_ms=request.recompute_ms,
                          expected_read_ms=request.recompute_ms, publication_ms=0)


def select_tier(request: TierRequest, candidates: Iterable[TierCandidate]) -> TierDecision:
    """Return the lowest eligible score, with ties ordered recompute, RAM, disk.

    Read cost per request is lookup plus expected restore or recompute latency.
    The amortized score adds publication time divided by expected_reuses.
    The count is future reuse opportunities, including hits and misses.
    A guaranteed hit needs independent evidence that the required state is
    present. An empirical hit probability of one is an estimate. Restart
    continuity is a verified cached-state requirement, so standalone
    recomputation cannot satisfy it. When recomputation is eligible, an
    optional margin requires the cache score to improve by strictly more
    than the specified number of milliseconds.
    """
    by_tier = {}
    for candidate in candidates:
        if candidate.tier in by_tier:
            raise ValueError(f"duplicate candidate for {candidate.tier.value}")
        by_tier[candidate.tier] = candidate
    recompute = _assess_recompute(request)
    assessments = [recompute]
    for tier in (Tier.RAM, Tier.DISK):
        candidate = by_tier.get(tier)
        assessment = (
            _assess(request, candidate) if candidate is not None
            else TierAssessment(tier, ("candidate_missing",))
        )
        if (
            request.minimum_savings_ms > 0
            and recompute.score_ms is not None
            and assessment.score_ms is not None
            and recompute.score_ms - assessment.score_ms <= request.minimum_savings_ms
        ):
            assessment = replace(assessment, reasons=("below_minimum_savings",))
        assessments.append(assessment)
    ranked = [row for row in assessments if row.score_ms is not None and not row.reasons]
    selected = min(ranked, key=lambda assessment: assessment.score_ms).tier if ranked else None
    return TierDecision(selected, tuple(assessments))
