from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

FEATURE_NAMES: tuple[str, str, str, str] = (
    "co_frac",
    "h2_frac",
    "ch4_frac",
    "bed_temp_c",
)


@dataclass(frozen=True)
class TarConfidenceConfig:
    variance_floor: float = 1e-12
    tar_penalty_slope: float = 0.35
    temp_reference_c: float = 850.0
    temp_drift_scale: float = 0.008
    min_confidence: float = 1e-6


@dataclass(frozen=True)
class CaloricAnchorStats:
    count: int
    anchors: tuple[Decimal, Decimal, Decimal, Decimal]
    sum_delta: tuple[Decimal, Decimal, Decimal, Decimal]
    sum_sq_delta: tuple[Decimal, Decimal, Decimal, Decimal]
    means: tuple[float, float, float, float]
    stds: tuple[float, float, float, float]
    zero_variance_channels: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "means": [round(v, 9) for v in self.means],
            "stds": [round(v, 9) for v in self.stds],
            "zero_variance_channels": list(self.zero_variance_channels),
        }


@dataclass(frozen=True)
class AlignedFeatureRow:
    lot_id: str
    reactor_id: str
    observed_ts: int
    standardized_features: tuple[float, float, float, float]
    tar_confidence: float
    lhv_kj_nm3: float
    flow_nm3_h: float

    def canonical_key(self) -> tuple[str, int, str]:
        return (self.reactor_id, self.observed_ts, self.lot_id)


@dataclass(frozen=True)
class ReactorAlignmentPack:
    stats: CaloricAnchorStats
    rows: tuple[AlignedFeatureRow, ...]
    is_empty_reactor: bool
    confidence_sum: float

    def to_summary(self) -> dict[str, Any]:
        return {
            "active_rows": len(self.rows),
            "is_empty_reactor": self.is_empty_reactor,
            "confidence_sum": round(self.confidence_sum, 9),
            "stats": self.stats.to_dict(),
        }
