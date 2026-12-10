from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from biomass_tar_calor.catalyst_step_acc.contracts import AccumulatorConfig
from biomass_tar_calor.catalyst_step_acc.service import CatalystStepAccService
from biomass_tar_calor.gasifier_ckpt_db.contracts import (
    CommitBatchRequest,
    GasifierVersionRow,
    RetractionLedgerReport,
    RollbackReport,
)
from biomass_tar_calor.gasifier_ckpt_db.service import GasifierCkptDbService
from biomass_tar_calor.reactor_shard_sum.service import ReactorShardSumService
from biomass_tar_calor.slag_outlier_gate.contracts import SlagGatePolicy
from biomass_tar_calor.slag_outlier_gate.service import SlagOutlierGateService
from biomass_tar_calor.syngas_lot_reader.contracts import SyngasLotRecord, WindowPolicy
from biomass_tar_calor.syngas_lot_reader.service import SyngasLotReaderService
from biomass_tar_calor.tar_caloric_align.contracts import CaloricAnchorStats
from biomass_tar_calor.tar_caloric_align.service import TarCaloricAlignService


@dataclass(frozen=True)
class PipelineCommitResponse:
    batch_key: str
    idempotent_replay: bool
    version_row: GasifierVersionRow
    reader_summary: dict[str, Any]
    alignment_summary: dict[str, Any]
    ledger_summary: dict[str, Any]
    slag_summary: dict[str, Any]
    step_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "idempotent_replay": self.idempotent_replay,
            "version": self.version_row.to_dict(),
            "reader": self.reader_summary,
            "alignment": self.alignment_summary,
            "ledger": self.ledger_summary,
            "slag_gate": self.slag_summary,
            "catalyst_step": self.step_summary,
        }


class GasifierCalorPipeline:
    """End-to-end orchestrator wiring lot slicing, alignment, reduction, gating, and checkpoints."""

    def __init__(
        self,
        db_path: str = ":memory:",
        slag_policy: SlagGatePolicy | None = None,
        acc_config: AccumulatorConfig | None = None,
    ) -> None:
        self.reader = SyngasLotReaderService()
        self.aligner = TarCaloricAlignService()
        self.reducer = ReactorShardSumService()
        self.db = GasifierCkptDbService(db_path=db_path)

        latest = self.db.get_latest_version()
        base_policy = slag_policy or SlagGatePolicy(policy_version=latest.policy_version)
        if base_policy.policy_version < latest.policy_version:
            base_policy = SlagGatePolicy(policy_version=latest.policy_version)
        self.slag_gate = SlagOutlierGateService(policy=base_policy)
        self.accumulator = CatalystStepAccService(
            config=acc_config,
            initial_state=latest.model_state,
        )

    def close(self) -> None:
        self.db.close()

    def current_status(self) -> dict[str, Any]:
        latest = self.db.get_latest_version()
        return {
            "latest_version": latest.to_dict(),
            "active_policy_version": self.slag_gate.active_policy_version,
            "pending_accumulator_lots": self.accumulator.pending_lot_count,
            "slag_holds_count": len(self.db.list_slag_holds()),
        }

    def commit_micro_batches(
        self,
        batch_key: str,
        raw_lots: Sequence[Mapping[str, object] | SyngasLotRecord],
        window_policy: WindowPolicy,
        submitted_policy_version: int | None = None,
        expected_version: int | None = None,
        micro_batch_size: int = 4,
    ) -> PipelineCommitResponse:
        latest = self.db.get_latest_version()
        policy_ver = latest.policy_version if submitted_policy_version is None else submitted_policy_version
        exp_ver = latest.version if expected_version is None else expected_version

        reader_report = self.reader.filter_and_order(raw_lots, window_policy)
        slices = self.reader.slice_micro_batches(raw_lots, window_policy, micro_batch_size=micro_batch_size)
        digest = self.reader.compute_canonical_digest(reader_report.active_lots)

        merged_stats: CaloricAnchorStats | None = None
        raw_shards = []
        for sl in slices:
            part_stats = self.aligner.compute_anchor_stats(sl.active_lots)
            merged_stats = (
                part_stats
                if merged_stats is None
                else self.aligner.merge_anchor_stats(merged_stats, part_stats)
            )
            raw_shards.append(self.reducer.build_contributions(sl.active_lots))

        raw_ledger = self.reducer.merge_contribution_shards(raw_shards)
        slag_audit = self.slag_gate.evaluate_ledger(raw_ledger, submitted_policy_version=policy_ver)

        weighted_shards = [
            self.reducer.build_contributions(sl.active_lots, reactor_weights=slag_audit.weight_map)
            for sl in slices
        ]
        weighted_ledger = self.reducer.merge_contribution_shards(weighted_shards)

        self.accumulator.clear_pending()
        final_pack = self.aligner.align_lots(reader_report.active_lots, stats=merged_stats)
        for sl in slices:
            part_pack = self.aligner.align_lots(sl.active_lots, stats=merged_stats)
            grad_shard = self.accumulator.compute_grad_shard(
                part_pack.rows,
                policy_version=policy_ver,
                reactor_weights=slag_audit.weight_map,
            )
            self.accumulator.accumulate_shard(grad_shard)

        previous_state = self.accumulator.state
        step_outcome = self.accumulator.finalize_step(expected_policy_version=policy_ver)

        commit_req = CommitBatchRequest(
            batch_key=batch_key,
            payload_digest=digest,
            expected_version=exp_ver,
            policy_version=policy_ver,
            ledger=weighted_ledger,
            model_state=step_outcome.new_state,
            slag_audit=slag_audit,
        )
        try:
            commit_res = self.db.commit_batch(commit_req)
        except Exception:
            self.accumulator.reset_for_epoch(previous_state.policy_version, previous_state)
            raise

        if commit_res.idempotent_replay:
            self.accumulator.reset_for_epoch(
                commit_res.version_row.policy_version,
                commit_res.version_row.model_state,
            )

        return PipelineCommitResponse(
            batch_key=batch_key,
            idempotent_replay=commit_res.idempotent_replay,
            version_row=commit_res.version_row,
            reader_summary=reader_report.summary_dict(),
            alignment_summary=final_pack.to_summary(),
            ledger_summary=weighted_ledger.to_dict(),
            slag_summary=slag_audit.to_dict(),
            step_summary=step_outcome.to_dict(),
        )

    def rollback_version(self, target_version: int, reason: str = "operator_rollback") -> RollbackReport:
        report = self.db.rollback_to_version(target_version=target_version, reason=reason)
        self.accumulator.reset_for_epoch(report.new_policy_version, report.restored_model_state)
        self.slag_gate.advance_policy_version(report.new_policy_version)
        return report

    def retract_batch(self, batch_key: str, reason: str = "late_reactor_retraction") -> RetractionLedgerReport:
        report = self.db.retract_reactor_batch(batch_key=batch_key, reason=reason)
        self.accumulator.reset_for_epoch(report.new_policy_version, report.restored_model_state)
        self.slag_gate.advance_policy_version(report.new_policy_version)
        return report

    def list_versions(self, limit: int = 50) -> list[dict[str, Any]]:
        return [row.to_dict() for row in self.db.list_versions(limit=limit)]
