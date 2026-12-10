from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SyngasLotRecord:
    lot_id: str
    reactor_id: str
    observed_ts: int
    co_frac: float
    h2_frac: float
    ch4_frac: float
    bed_temp_c: float
    tar_load_g_nm3: float
    lhv_kj_nm3: float
    flow_nm3_h: float
    is_purge_n2: bool = False
    is_padding: bool = False
    feedstock_tag: str = "straw_pellet"

    def canonical_key(self) -> tuple[str, int, str]:
        return (self.reactor_id, self.observed_ts, self.lot_id)

    def feature_tuple(self) -> tuple[float, float, float, float]:
        return (self.co_frac, self.h2_frac, self.ch4_frac, self.bed_temp_c)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lot_id": self.lot_id,
            "reactor_id": self.reactor_id,
            "observed_ts": self.observed_ts,
            "co_frac": self.co_frac,
            "h2_frac": self.h2_frac,
            "ch4_frac": self.ch4_frac,
            "bed_temp_c": self.bed_temp_c,
            "tar_load_g_nm3": self.tar_load_g_nm3,
            "lhv_kj_nm3": self.lhv_kj_nm3,
            "flow_nm3_h": self.flow_nm3_h,
            "is_purge_n2": self.is_purge_n2,
            "is_padding": self.is_padding,
            "feedstock_tag": self.feedstock_tag,
        }


@dataclass(frozen=True)
class WindowPolicy:
    window_start_ts: int | None
    window_cutoff_ts: int
    min_flow_nm3_h: float = 1e-6
    deduplicate_lots: bool = True

    def validate(self) -> None:
        if self.window_start_ts is not None and self.window_start_ts > self.window_cutoff_ts:
            raise ValueError("window_start_ts must not exceed window_cutoff_ts")
        if self.min_flow_nm3_h < 0.0:
            raise ValueError("min_flow_nm3_h must be non-negative")


@dataclass(frozen=True)
class SlicedReactorBatch:
    batch_index: int
    reactor_ids: tuple[str, ...]
    active_lots: tuple[SyngasLotRecord, ...]
    masked_count: int
    future_rejected_count: int
    stale_pre_window_count: int


@dataclass(frozen=True)
class LotReaderReport:
    total_input_lots: int
    active_lots: tuple[SyngasLotRecord, ...]
    purge_excluded_ids: tuple[str, ...] = field(default_factory=tuple)
    padding_excluded_ids: tuple[str, ...] = field(default_factory=tuple)
    invalid_telemetry_ids: tuple[str, ...] = field(default_factory=tuple)
    future_cutoff_ids: tuple[str, ...] = field(default_factory=tuple)
    pre_window_ids: tuple[str, ...] = field(default_factory=tuple)
    duplicate_dropped_ids: tuple[str, ...] = field(default_factory=tuple)

    def active_by_reactor(self) -> dict[str, tuple[SyngasLotRecord, ...]]:
        grouped: dict[str, list[SyngasLotRecord]] = {}
        for lot in self.active_lots:
            grouped.setdefault(lot.reactor_id, []).append(lot)
        return {rid: tuple(rows) for rid, rows in sorted(grouped.items())}

    def summary_dict(self) -> dict[str, Any]:
        return {
            "total_input_lots": self.total_input_lots,
            "active_count": len(self.active_lots),
            "purge_excluded": len(self.purge_excluded_ids),
            "padding_excluded": len(self.padding_excluded_ids),
            "invalid_telemetry": len(self.invalid_telemetry_ids),
            "future_cutoff_rejected": len(self.future_cutoff_ids),
            "pre_window_rejected": len(self.pre_window_ids),
            "duplicate_dropped": len(self.duplicate_dropped_ids),
        }
