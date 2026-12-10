from __future__ import annotations

from dataclasses import replace
import random
import time
import tracemalloc
from typing import Sequence

from biomass_tar_calor.calor_replay_probe.contracts import (
    FaultReplayReport,
    MemoryProbeReport,
    MemoryScalingSample,
    ParityProbeReport,
    ParityScenarioResult,
)
from biomass_tar_calor.catalyst_step_acc.contracts import CalorificModelState, PolicyFenceError
from biomass_tar_calor.catalyst_step_acc.service import CatalystStepAccService
from biomass_tar_calor.gasifier_ckpt_db.contracts import (
    BatchAlreadyRetractedError,
    BatchNotFoundError,
    CommitBatchRequest,
)
from biomass_tar_calor.gasifier_ckpt_db.service import GasifierCkptDbService
from biomass_tar_calor.reactor_shard_sum.service import ReactorShardSumService
from biomass_tar_calor.slag_outlier_gate.contracts import StalePolicyVersionError
from biomass_tar_calor.slag_outlier_gate.service import SlagOutlierGateService
from biomass_tar_calor.syngas_lot_reader.contracts import SyngasLotRecord, WindowPolicy
from biomass_tar_calor.syngas_lot_reader.service import SyngasLotReaderService
from biomass_tar_calor.tar_caloric_align.contracts import CaloricAnchorStats
from biomass_tar_calor.tar_caloric_align.service import TarCaloricAlignService


class CalorReplayProbeService:
    """Verifies multi-topology batch parity, O(N) memory scaling, and fault replay safety."""

    def __init__(self) -> None:
        self._reader = SyngasLotReaderService()
        self._aligner = TarCaloricAlignService()
        self._reducer = ReactorShardSumService()

    def generate_synthetic_lots(self, count: int, seed: int = 42, base_ts: int = 1733702400) -> list[SyngasLotRecord]:
        rng = random.Random(seed)
        reactors = ("GF-A1", "GF-B2", "GF-C3", "GF-D4")
        lots: list[SyngasLotRecord] = []
        for idx in range(count):
            rid = reactors[idx % len(reactors)]
            co = 20.5 + rng.uniform(-1.5, 2.5)
            h2 = 16.0 + rng.uniform(-1.2, 2.1)
            ch4 = 3.3 + rng.uniform(-0.4, 0.7)
            temp = 840.0 + rng.uniform(-15.0, 22.0)
            tar = 1.4 + rng.uniform(0.0, 1.2)
            lhv = 180.0 * co + 108.0 * h2 + 358.0 * ch4 - 18.0 * tar + rng.uniform(-25.0, 25.0)
            flow = 135.0 + rng.uniform(0.0, 35.0)
            lots.append(
                SyngasLotRecord(
                    lot_id=f"SYN-{idx:05d}", reactor_id=rid, observed_ts=base_ts + idx * 15,
                    co_frac=round(co, 4), h2_frac=round(h2, 4), ch4_frac=round(ch4, 4),
                    bed_temp_c=round(temp, 3), tar_load_g_nm3=round(tar, 4),
                    lhv_kj_nm3=round(lhv, 3), flow_nm3_h=round(flow, 3),
                )
            )
        return lots

    def _execute_partitioned(
        self, lot_groups: Sequence[Sequence[SyngasLotRecord]], policy: WindowPolicy, policy_version: int = 1,
    ) -> tuple[str, str, int, CalorificModelState]:
        filtered_groups: list[tuple[SyngasLotRecord, ...]] = []
        merged_stats: CaloricAnchorStats | None = None
        contrib_shards = []

        for grp in lot_groups:
            active = self._reader.filter_and_order(grp, policy).active_lots
            filtered_groups.append(active)
            part_stats = self._aligner.compute_anchor_stats(active)
            merged_stats = part_stats if merged_stats is None else self._aligner.merge_anchor_stats(merged_stats, part_stats)
            contrib_shards.append(self._reducer.build_contributions(active))

        raw_ledger = self._reducer.merge_contribution_shards(contrib_shards)
        gate = SlagOutlierGateService()
        gate.advance_policy_version(policy_version)
        audit = gate.evaluate_ledger(raw_ledger, submitted_policy_version=policy_version)

        weighted_shards = [self._reducer.build_contributions(active, reactor_weights=audit.weight_map) for active in filtered_groups]
        weighted_ledger = self._reducer.merge_contribution_shards(weighted_shards)

        init_state = CalorificModelState(step=0, policy_version=policy_version, weights=(0.15, 0.12, 0.08, 0.05), bias=1.0)
        acc = CatalystStepAccService(initial_state=init_state)
        for active in filtered_groups:
            pack = self._aligner.align_lots(active, stats=merged_stats)
            shard = acc.compute_grad_shard(pack.rows, policy_version=policy_version, reactor_weights=audit.weight_map)
            acc.accumulate_shard(shard)
        outcome = acc.finalize_step(expected_policy_version=policy_version)
        return str(weighted_ledger.total_energy_kj), str(weighted_ledger.weighted_lhv_kj_nm3), weighted_ledger.active_lot_count, outcome.new_state

    def _inject_masked_and_future_frames(self, base_lots: Sequence[SyngasLotRecord], policy: WindowPolicy) -> list[SyngasLotRecord]:
        padded: list[SyngasLotRecord] = []
        for idx, item in enumerate(base_lots):
            padded.append(item)
            if idx % 2 == 0:
                padded.append(SyngasLotRecord(
                    lot_id=f"PURGE-{idx}", reactor_id=item.reactor_id, observed_ts=item.observed_ts,
                    co_frac=0.0, h2_frac=0.0, ch4_frac=0.0, bed_temp_c=800.0,
                    tar_load_g_nm3=0.0, lhv_kj_nm3=0.0, flow_nm3_h=80.0, is_purge_n2=True,
                ))
            if idx % 3 == 0:
                padded.append(SyngasLotRecord(
                    lot_id=f"PAD-{idx}", reactor_id=item.reactor_id, observed_ts=item.observed_ts,
                    co_frac=99.0, h2_frac=99.0, ch4_frac=99.0, bed_temp_c=999.0,
                    tar_load_g_nm3=0.0, lhv_kj_nm3=9999.0, flow_nm3_h=0.0, is_padding=True,
                ))
        padded.append(SyngasLotRecord(
            lot_id="FUTURE-LEAK-999", reactor_id="GF-A1", observed_ts=policy.window_cutoff_ts + 600,
            co_frac=30.0, h2_frac=25.0, ch4_frac=6.0, bed_temp_c=900.0,
            tar_load_g_nm3=0.5, lhv_kj_nm3=8100.0, flow_nm3_h=200.0,
        ))
        return padded

    def run_parity_probe(self, lots: Sequence[SyngasLotRecord], policy: WindowPolicy, seed: int = 19) -> ParityProbeReport:
        base_lots = list(self._reader.filter_and_order(lots, policy).active_lots)
        shuffled = list(base_lots)
        random.Random(seed).shuffle(shuffled)
        reactor_shards = [list(s.active_lots) for s in self._reader.partition_by_reactor(base_lots, policy, reverse_reactors=True)]
        padded_stream = self._inject_masked_and_future_frames(base_lots, policy)

        topologies = (
            ("full_batch", [base_lots]),
            ("single_item", [[item] for item in base_lots]),
            ("micro_batch", [base_lots[i : i + 3] for i in range(0, len(base_lots), 3)]),
            ("shuffled", [shuffled[i : i + 2] for i in range(0, len(shuffled), 2)]),
            ("multi_reactor_sharded", reactor_shards),
            ("purge_padded", [padded_stream[i : i + 4] for i in range(0, len(padded_stream), 4)]),
        )

        base_energy, base_lhv, base_cnt, base_state = self._execute_partitioned([base_lots], policy)
        results: list[ParityScenarioResult] = []
        worst_diff = 0.0
        all_ok = True

        for mode_name, groups in topologies:
            energy_str, lhv_str, active_cnt, state = self._execute_partitioned(groups, policy)
            energy_match = energy_str == base_energy and lhv_str == base_lhv and active_cnt == base_cnt
            max_diff = max([abs(state.weights[i] - base_state.weights[i]) for i in range(4)] + [abs(state.bias - base_state.bias)])
            worst_diff = max(worst_diff, max_diff)
            if not energy_match or max_diff > 1e-12:
                all_ok = False
            results.append(ParityScenarioResult(
                mode=mode_name, active_lot_count=active_cnt, total_energy_kj=energy_str,
                weighted_lhv_kj_nm3=lhv_str, model_weights=state.weights, model_bias=state.bias,
                energy_exact_match=energy_match, max_weight_abs_diff=max_diff,
            ))

        return ParityProbeReport(baseline_mode="full_batch", all_invariant=all_ok, max_weight_abs_diff=worst_diff, scenarios=tuple(results))

    def run_memory_probe(self, sizes: Sequence[int] = (60, 180, 360)) -> MemoryProbeReport:
        samples: list[MemoryScalingSample] = []
        for size in sizes:
            lots = self.generate_synthetic_lots(size, seed=77 + size)
            policy = WindowPolicy(window_start_ts=lots[0].observed_ts, window_cutoff_ts=lots[-1].observed_ts + 10)
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            tracemalloc.reset_peak()
            t0 = time.perf_counter()
            self._execute_partitioned([lots[i : i + 12] for i in range(0, len(lots), 12)], policy)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            samples.append(MemoryScalingSample(lot_count=size, peak_bytes=peak, bytes_per_lot=peak / max(size, 1), elapsed_ms=elapsed_ms))

        slope_ratio = (samples[-1].bytes_per_lot / max(samples[0].bytes_per_lot, 1.0)) if len(samples) >= 2 else 1.0
        return MemoryProbeReport(linear_scaling_ok=slope_ratio <= 2.2, slope_ratio=slope_ratio, samples=tuple(samples))

    def run_fault_replay(self, lots: Sequence[SyngasLotRecord], policy: WindowPolicy) -> FaultReplayReport:
        parity = self.run_parity_probe(lots, policy)
        active_lots = self._reader.filter_and_order(lots, policy).active_lots
        ledger = self._reducer.reduce_lots(active_lots)

        gate = SlagOutlierGateService()
        gate.advance_policy_version(3)
        stale_rejected = False
        try:
            gate.evaluate_ledger(ledger, submitted_policy_version=2)
        except StalePolicyVersionError:
            stale_rejected = True

        all_contribs = self._reducer.build_contributions(active_lots)
        target_reactor = active_lots[-1].reactor_id if active_lots else "GF-A1"
        retract_receipt = self._reducer.retract_contributions(all_contribs, [target_reactor])
        fresh_without = self._reducer.reduce_lots([c for c in active_lots if c.reactor_id != target_reactor])
        retraction_exact = (
            retract_receipt.remaining_ledger.total_energy_kj == fresh_without.total_energy_kj
            and retract_receipt.remaining_ledger.weighted_lhv_kj_nm3 == fresh_without.weighted_lhv_kj_nm3
        )

        db = GasifierCkptDbService(":memory:")
        try:
            gate_ok = SlagOutlierGateService()
            audit = gate_ok.evaluate_ledger(ledger, submitted_policy_version=1)
            acc = CatalystStepAccService()
            pack = self._aligner.align_lots(active_lots)
            shard = acc.compute_grad_shard(pack.rows, policy_version=1, reactor_weights=audit.weight_map)
            acc.accumulate_shard(shard)
            outcome = acc.finalize_step(expected_policy_version=1)

            req = CommitBatchRequest(
                batch_key="replay-batch-001", payload_digest=self._reader.compute_canonical_digest(active_lots),
                expected_version=0, policy_version=1, ledger=ledger, model_state=outcome.new_state, slag_audit=audit,
                receipt={"marker": "original"},
            )
            c1, c2 = db.commit_batch(req), db.commit_batch(req)
            idempotent_ok = (
                (not c1.idempotent_replay) and c2.idempotent_replay
                and c1.version_row.version == c2.version_row.version
            )
            # A stale ``expected_version`` replay must still return the stored receipt
            # verbatim and must not create a new version.
            replay_exact = (
                c2.receipt is not None and c2.receipt.get("marker") == "original"
                and db.get_latest_version().version == c1.version_row.version
            )

            # Commit two followers, then retract the *first* tail batch out of order.
            f2 = replace(req, batch_key="replay-batch-002", payload_digest="digest-002",
                         expected_version=c1.version_row.version)
            f3 = replace(req, batch_key="replay-batch-003", payload_digest="digest-003",
                         expected_version=c1.version_row.version + 1)
            db.commit_batch(f2)
            c3 = db.commit_batch(f3)
            head_before_retract = db.get_latest_version()
            rep = db.retract_reactor_batch("replay-batch-002", reason="out_of_order")
            continues_valid = rep.restored_model_state.weights == c3.version_row.model_state.weights

            # Missing vs duplicate retraction must be distinguishable and side-effect free.
            distinct = True
            snapshot = db.get_latest_version()
            try:
                db.retract_reactor_batch("replay-batch-002", reason="duplicate")
            except BatchAlreadyRetractedError:
                pass
            except BatchNotFoundError:
                distinct = False
            try:
                db.retract_reactor_batch("never-committed", reason="missing")
            except BatchNotFoundError:
                pass
            except BatchAlreadyRetractedError:
                distinct = False
            distinct = distinct and db.get_latest_version() == snapshot

            acc.accumulate_shard(acc.compute_grad_shard(pack.rows[:1], policy_version=1))
            rb = db.rollback_to_version(0, reason="fault_replay_isolation")
            acc.reset_for_epoch(rb.new_policy_version, rb.restored_model_state)
            gate_ok.advance_policy_version(rb.new_policy_version)

            stale_shard_blocked = False
            try:
                acc.accumulate_shard(shard)
            except PolicyFenceError:
                stale_shard_blocked = True
            rollback_isolated = acc.pending_lot_count == 0 and stale_shard_blocked
        finally:
            db.close()

        all_passed = (
            parity.all_invariant and stale_rejected and retraction_exact and rollback_isolated
            and idempotent_ok and replay_exact and continues_valid and distinct
        )
        return FaultReplayReport(
            parity=parity, stale_policy_rejected=stale_rejected, late_retraction_exact=retraction_exact,
            rollback_isolated_pending=rollback_isolated, idempotent_replay_verified=idempotent_ok,
            all_passed=all_passed, retraction_error_distinct=distinct,
            retraction_continues_last_valid=continues_valid, replay_receipt_exact=replay_exact,
        )
