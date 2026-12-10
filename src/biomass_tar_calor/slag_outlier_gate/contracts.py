from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class StalePolicyVersionError(ValueError):
    """Raised when a batch or reactor telemetry gate uses an outdated policy generation."""

    def __init__(self, expected_version: int, submitted_version: int) -> None:
        self.expected_version = expected_version
        self.submitted_version = submitted_version
        super().__init__(
            f"Stale slag gate policy version {submitted_version}; active policy is {expected_version}"
        )


@dataclass(frozen=True)
class SlagGatePolicy:
    policy_version: int = 1
    tar_warn_g_nm3: float = 6.0
    tar_quarantine_g_nm3: float = 15.0
    temp_drop_warn_c: float = 45.0
    temp_drop_quarantine_c: float = 110.0
    lhv_deviation_z_warn: float = 2.0
    lhv_deviation_z_quarantine: float = 3.5
    attenuation_slope: float = 0.65
    min_attenuated_weight: float = 0.10


@dataclass(frozen=True)
class ReactorThermalMetrics:
    reactor_id: str
    active_lots: int
    mean_tar_g_nm3: float
    mean_bed_temp_c: float
    weighted_lhv_kj_nm3: float
    raw_thermal_score: float


@dataclass(frozen=True)
class SlagGateDecision:
    reactor_id: str
    policy_version: int
    severity_score: float
    normalized_risk_prob: float
    attenuation_weight: float
    quarantined: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "reactor_id": self.reactor_id,
            "policy_version": self.policy_version,
            "severity_score": round(self.severity_score, 6),
            "normalized_risk_prob": round(self.normalized_risk_prob, 9),
            "attenuation_weight": round(self.attenuation_weight, 6),
            "quarantined": self.quarantined,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SlagAuditBatch:
    policy_version: int
    decisions: tuple[SlagGateDecision, ...]
    quarantined_reactors: tuple[str, ...]
    attenuated_reactors: tuple[str, ...]
    weight_map: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "quarantined_reactors": list(self.quarantined_reactors),
            "attenuated_reactors": list(self.attenuated_reactors),
            "weight_map": {k: round(v, 6) for k, v in sorted(self.weight_map.items())},
            "decisions": [d.to_dict() for d in self.decisions],
        }
