from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class ShardReductionConfig:
    decimal_precision: int = 28
    energy_quantum: str = "0.000000001"
    flow_quantum: str = "0.000000001"


@dataclass(frozen=True)
class ReactorContribution:
    reactor_id: str
    lot_id: str
    observed_ts: int
    energy_kj: Decimal
    flow_nm3: Decimal
    tar_mass_g: Decimal
    bed_temp_weighted: Decimal

    def canonical_key(self) -> tuple[str, int, str]:
        return (self.reactor_id, self.observed_ts, self.lot_id)


@dataclass(frozen=True)
class ReactorEnergySubtotal:
    reactor_id: str
    active_lot_count: int
    total_energy_kj: Decimal
    total_flow_nm3: Decimal
    weighted_lhv_kj_nm3: Decimal
    mean_tar_g_nm3: Decimal
    mean_bed_temp_c: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {
            "reactor_id": self.reactor_id,
            "active_lot_count": self.active_lot_count,
            "total_energy_kj": str(self.total_energy_kj),
            "total_flow_nm3": str(self.total_flow_nm3),
            "weighted_lhv_kj_nm3": str(self.weighted_lhv_kj_nm3),
            "mean_tar_g_nm3": str(self.mean_tar_g_nm3),
            "mean_bed_temp_c": str(self.mean_bed_temp_c),
        }


@dataclass(frozen=True)
class QuantizedEnergyLedger:
    active_lot_count: int
    total_energy_kj: Decimal
    total_flow_nm3: Decimal
    weighted_lhv_kj_nm3: Decimal
    total_tar_mass_g: Decimal
    mean_tar_g_nm3: Decimal
    reactor_subtotals: tuple[ReactorEnergySubtotal, ...]
    lot_keys: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_lot_count": self.active_lot_count,
            "total_energy_kj": str(self.total_energy_kj),
            "total_flow_nm3": str(self.total_flow_nm3),
            "weighted_lhv_kj_nm3": str(self.weighted_lhv_kj_nm3),
            "total_tar_mass_g": str(self.total_tar_mass_g),
            "mean_tar_g_nm3": str(self.mean_tar_g_nm3),
            "reactor_subtotals": [item.to_dict() for item in self.reactor_subtotals],
            "lot_keys": list(self.lot_keys),
        }


@dataclass(frozen=True)
class RetractionReceipt:
    retracted_lot_keys: tuple[str, ...]
    remaining_ledger: QuantizedEnergyLedger
    energy_removed_kj: Decimal
    flow_removed_nm3: Decimal
