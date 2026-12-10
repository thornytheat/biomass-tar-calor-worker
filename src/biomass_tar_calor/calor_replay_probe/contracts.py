from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParityScenarioResult:
    mode: str
    active_lot_count: int
    total_energy_kj: str
    weighted_lhv_kj_nm3: str
    model_weights: tuple[float, float, float, float]
    model_bias: float
    energy_exact_match: bool
    max_weight_abs_diff: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "active_lot_count": self.active_lot_count,
            "total_energy_kj": self.total_energy_kj,
            "weighted_lhv_kj_nm3": self.weighted_lhv_kj_nm3,
            "model_weights": [round(w, 12) for w in self.model_weights],
            "model_bias": round(self.model_bias, 12),
            "energy_exact_match": self.energy_exact_match,
            "max_weight_abs_diff": self.max_weight_abs_diff,
        }


@dataclass(frozen=True)
class ParityProbeReport:
    baseline_mode: str
    all_invariant: bool
    max_weight_abs_diff: float
    scenarios: tuple[ParityScenarioResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_mode": self.baseline_mode,
            "all_invariant": self.all_invariant,
            "max_weight_abs_diff": self.max_weight_abs_diff,
            "scenarios": [s.to_dict() for s in self.scenarios],
        }


@dataclass(frozen=True)
class MemoryScalingSample:
    lot_count: int
    peak_bytes: int
    bytes_per_lot: float
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_count": self.lot_count,
            "peak_bytes": self.peak_bytes,
            "bytes_per_lot": round(self.bytes_per_lot, 2),
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


@dataclass(frozen=True)
class MemoryProbeReport:
    linear_scaling_ok: bool
    slope_ratio: float
    samples: tuple[MemoryScalingSample, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "linear_scaling_ok": self.linear_scaling_ok,
            "slope_ratio": round(self.slope_ratio, 4),
            "samples": [s.to_dict() for s in self.samples],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    parity: ParityProbeReport
    stale_policy_rejected: bool
    late_retraction_exact: bool
    rollback_isolated_pending: bool
    idempotent_replay_verified: bool
    all_passed: bool
    retraction_error_distinct: bool = True
    retraction_continues_last_valid: bool = True
    replay_receipt_exact: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "parity": self.parity.to_dict(),
            "stale_policy_rejected": self.stale_policy_rejected,
            "late_retraction_exact": self.late_retraction_exact,
            "rollback_isolated_pending": self.rollback_isolated_pending,
            "idempotent_replay_verified": self.idempotent_replay_verified,
            "retraction_error_distinct": self.retraction_error_distinct,
            "retraction_continues_last_valid": self.retraction_continues_last_valid,
            "replay_receipt_exact": self.replay_receipt_exact,
            "all_passed": self.all_passed,
        }
