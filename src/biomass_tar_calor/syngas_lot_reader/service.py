from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from biomass_tar_calor.syngas_lot_reader.contracts import (
    LotReaderReport,
    SlicedReactorBatch,
    SyngasLotRecord,
    WindowPolicy,
)

REQUIRED_NUMERIC_KEYS = (
    "co_frac",
    "h2_frac",
    "ch4_frac",
    "bed_temp_c",
    "tar_load_g_nm3",
    "lhv_kj_nm3",
    "flow_nm3_h",
)


class SyngasLotReaderService:
    """Ingests gasifier analyzer lots with causal windowing and mask isolation."""

    def parse_record(self, raw: Mapping[str, object] | SyngasLotRecord) -> SyngasLotRecord:
        if isinstance(raw, SyngasLotRecord):
            return raw
        lot_id = str(raw["lot_id"]).strip()
        reactor_id = str(raw["reactor_id"]).strip()
        if not lot_id or not reactor_id:
            raise ValueError("lot_id and reactor_id must be non-empty strings")
        observed_ts = int(raw["observed_ts"])
        numeric_vals: dict[str, float] = {}
        for key in REQUIRED_NUMERIC_KEYS:
            val = float(raw[key])
            numeric_vals[key] = val
        return SyngasLotRecord(
            lot_id=lot_id,
            reactor_id=reactor_id,
            observed_ts=observed_ts,
            co_frac=numeric_vals["co_frac"],
            h2_frac=numeric_vals["h2_frac"],
            ch4_frac=numeric_vals["ch4_frac"],
            bed_temp_c=numeric_vals["bed_temp_c"],
            tar_load_g_nm3=numeric_vals["tar_load_g_nm3"],
            lhv_kj_nm3=numeric_vals["lhv_kj_nm3"],
            flow_nm3_h=numeric_vals["flow_nm3_h"],
            is_purge_n2=bool(raw.get("is_purge_n2", False)),
            is_padding=bool(raw.get("is_padding", False)),
            feedstock_tag=str(raw.get("feedstock_tag", "straw_pellet")).strip() or "straw_pellet",
        )

    def load_run_file(self, path: str | Path) -> tuple[WindowPolicy, list[SyngasLotRecord], dict[str, object]]:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        policy = WindowPolicy(
            window_start_ts=payload.get("window_start_ts"),
            window_cutoff_ts=int(payload["window_cutoff_ts"]),
        )
        policy.validate()
        lots = [self.parse_record(entry) for entry in payload.get("lots", [])]
        meta = {
            "run_id": str(payload.get("run_id", Path(path).stem)),
            "policy_version": int(payload.get("policy_version", 1)),
        }
        return policy, lots, meta

    def _has_valid_telemetry(self, lot: SyngasLotRecord, min_flow: float) -> bool:
        values = (
            lot.co_frac,
            lot.h2_frac,
            lot.ch4_frac,
            lot.bed_temp_c,
            lot.tar_load_g_nm3,
            lot.lhv_kj_nm3,
            lot.flow_nm3_h,
        )
        if not all(math.isfinite(v) for v in values):
            return False
        if lot.flow_nm3_h < min_flow or lot.flow_nm3_h <= 0.0:
            return False
        if lot.tar_load_g_nm3 < 0.0:
            return False
        return True

    def filter_and_order(
        self,
        records: Iterable[Mapping[str, object] | SyngasLotRecord],
        policy: WindowPolicy,
    ) -> LotReaderReport:
        policy.validate()
        parsed = [self.parse_record(item) for item in records]
        canonical_sorted = sorted(parsed, key=lambda rec: rec.canonical_key())

        active: list[SyngasLotRecord] = []
        purge_ids: list[str] = []
        padding_ids: list[str] = []
        invalid_ids: list[str] = []
        future_ids: list[str] = []
        pre_window_ids: list[str] = []
        dup_ids: list[str] = []
        seen_keys: set[tuple[str, str]] = set()

        for lot in canonical_sorted:
            if lot.is_padding:
                padding_ids.append(lot.lot_id)
                continue
            if lot.is_purge_n2:
                purge_ids.append(lot.lot_id)
                continue
            if lot.observed_ts > policy.window_cutoff_ts:
                future_ids.append(lot.lot_id)
                continue
            if policy.window_start_ts is not None and lot.observed_ts < policy.window_start_ts:
                pre_window_ids.append(lot.lot_id)
                continue
            if not self._has_valid_telemetry(lot, policy.min_flow_nm3_h):
                invalid_ids.append(lot.lot_id)
                continue
            lot_key = (lot.reactor_id, lot.lot_id)
            if policy.deduplicate_lots and lot_key in seen_keys:
                dup_ids.append(lot.lot_id)
                continue
            seen_keys.add(lot_key)
            active.append(lot)

        return LotReaderReport(
            total_input_lots=len(parsed),
            active_lots=tuple(active),
            purge_excluded_ids=tuple(purge_ids),
            padding_excluded_ids=tuple(padding_ids),
            invalid_telemetry_ids=tuple(invalid_ids),
            future_cutoff_ids=tuple(future_ids),
            pre_window_ids=tuple(pre_window_ids),
            duplicate_dropped_ids=tuple(dup_ids),
        )

    def slice_micro_batches(
        self,
        records: Sequence[Mapping[str, object] | SyngasLotRecord],
        policy: WindowPolicy,
        micro_batch_size: int,
    ) -> list[SlicedReactorBatch]:
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        report = self.filter_and_order(records, policy)
        return self.slice_report(report, micro_batch_size)

    def slice_report(
        self,
        report: LotReaderReport,
        micro_batch_size: int,
    ) -> list[SlicedReactorBatch]:
        """Slice an already-filtered report, avoiding a second mask/dedup pass."""
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        total_masked = (
            len(report.purge_excluded_ids)
            + len(report.padding_excluded_ids)
            + len(report.invalid_telemetry_ids)
        )
        total_future = len(report.future_cutoff_ids)
        total_stale = len(report.pre_window_ids)
        active = report.active_lots
        if not active:
            return [
                SlicedReactorBatch(
                    batch_index=0,
                    reactor_ids=(),
                    active_lots=(),
                    masked_count=total_masked,
                    future_rejected_count=total_future,
                    stale_pre_window_count=total_stale,
                )
            ]
        batches: list[SlicedReactorBatch] = []
        for idx in range(0, len(active), micro_batch_size):
            chunk = active[idx : idx + micro_batch_size]
            reactors = tuple(sorted({lot.reactor_id for lot in chunk}))
            is_first = idx == 0
            batches.append(
                SlicedReactorBatch(
                    batch_index=len(batches),
                    reactor_ids=reactors,
                    active_lots=chunk,
                    masked_count=total_masked if is_first else 0,
                    future_rejected_count=total_future if is_first else 0,
                    stale_pre_window_count=total_stale if is_first else 0,
                )
            )
        return batches

    def partition_by_reactor(
        self,
        records: Sequence[Mapping[str, object] | SyngasLotRecord],
        policy: WindowPolicy,
        reverse_reactors: bool = False,
    ) -> list[SlicedReactorBatch]:
        report = self.filter_and_order(records, policy)
        grouped = report.active_by_reactor()
        reactor_keys = sorted(grouped.keys(), reverse=reverse_reactors)
        total_masked = (
            len(report.purge_excluded_ids)
            + len(report.padding_excluded_ids)
            + len(report.invalid_telemetry_ids)
        )
        if not reactor_keys:
            return [
                SlicedReactorBatch(
                    batch_index=0,
                    reactor_ids=(),
                    active_lots=(),
                    masked_count=total_masked,
                    future_rejected_count=len(report.future_cutoff_ids),
                    stale_pre_window_count=len(report.pre_window_ids),
                )
            ]
        shards: list[SlicedReactorBatch] = []
        for idx, rid in enumerate(reactor_keys):
            shards.append(
                SlicedReactorBatch(
                    batch_index=idx,
                    reactor_ids=(rid,),
                    active_lots=grouped[rid],
                    masked_count=total_masked if idx == 0 else 0,
                    future_rejected_count=len(report.future_cutoff_ids) if idx == 0 else 0,
                    stale_pre_window_count=len(report.pre_window_ids) if idx == 0 else 0,
                )
            )
        return shards

    def compute_canonical_digest(self, lots: Sequence[SyngasLotRecord]) -> str:
        ordered = sorted(lots, key=lambda item: item.canonical_key())
        canonical_payload = [item.to_dict() for item in ordered]
        raw_bytes = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw_bytes).hexdigest()
