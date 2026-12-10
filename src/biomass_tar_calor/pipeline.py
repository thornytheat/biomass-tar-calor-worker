from __future__ import annotations

from dataclasses import dataclass, replace
import json
import threading
from typing import Any, Mapping, Sequence

from biomass_tar_calor.catalyst_step_acc.contracts import (
    AccumulatorConfig,
    CalorificModelState,
)
from biomass_tar_calor.catalyst_step_acc.service import (
    CatalystStepAccService,
    apply_grad_shards,
    compute_grad_shard_for_state,
)
from biomass_tar_calor.gasifier_ckpt_db.contracts import (
    BatchNotActiveError,
    CommitBatchRequest,
    GasifierVersionRow,
    IdempotencyMismatchError,
    RetractionLedgerReport,
    RollbackReport,
    VersionConflictError,
)
from biomass_tar_calor.gasifier_ckpt_db.service import GasifierCkptDbService
from biomass_tar_calor.reactor_shard_sum.service import ReactorShardSumService
from biomass_tar_calor.slag_outlier_gate.contracts import (
    SlagAuditBatch,
    SlagGatePolicy,
    StalePolicyVersionError,
)
from biomass_tar_calor.slag_outlier_gate.service import SlagOutlierGateService
from biomass_tar_calor.syngas_lot_reader.contracts import SyngasLotRecord, WindowPolicy
from biomass_tar_calor.syngas_lot_reader.service import SyngasLotReaderService
from biomass_tar_calor.tar_caloric_align.contracts import CaloricAnchorStats
from biomass_tar_calor.tar_caloric_align.service import TarCaloricAlignService

# Bounded optimistic retries: an overlapping rollback/retraction invalidates the
# prepared head, so the commit re-bases onto the freshly committed head. Small enough
# to avoid pathological contention, large enough to absorb normal overlap.
MAX_COMMIT_RETRIES = 16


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
    stored_body: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.stored_body is not None:
            body = dict(self.stored_body)
            body["idempotent_replay"] = self.idempotent_replay
            return body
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


@dataclass(frozen=True)
class _PreparedBatch:
    reader_summary: dict[str, Any]
    alignment_summary: dict[str, Any]
    raw_ledger: Any
    slices: tuple[Any, ...]
    merged_stats: CaloricAnchorStats
    digest: str
    aligned_packs: tuple[Any, ...] = ()


class GasifierCalorPipeline:
    """End-to-end orchestrator wiring lot slicing, alignment, reduction, gating, and checkpoints.

    Concurrency model
    -----------------
    Independent gasifier groups may submit concurrently. Expensive, input-only work
    (reader masking, anchor statistics, exact reduction, alignment) runs without any
    shared mutable state. The optimizer step and checkpoint write are guarded by the
    ledger's optimistic ``expected_version`` compare-and-set: when a rollback or another
    commit lands first, the loser re-bases on the freshly committed head instead of
    publishing weights derived from a stale parent. This keeps serial-equivalent
    stability while letting independent groups make progress in parallel.
    """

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
        # Guards the shared accumulator/slag-gate mirrors only. Never held across the
        # expensive preparation phase, so independent groups still compute in parallel.
        self._state_lock = threading.RLock()
        # Serializes the read-head -> evaluate -> step -> commit tail within this
        # process. Preparation (reader, moments, reduction, alignment) runs unlocked in
        # parallel; only the short transactional tail is exclusive, which avoids the
        # wasted retry storm from many threads optimistically racing the same head while
        # still retrying cleanly against other processes.
        self._commit_lock = threading.Lock()

    def close(self) -> None:
        self.db.close()

    def _gate_policy_for(self, policy_version: int) -> SlagGatePolicy:
        with self._state_lock:
            base = self.slag_gate.policy
        return replace(base, policy_version=policy_version)

    def _assert_live_policy(self, submitted_policy_version: int | None) -> None:
        """Reject stale submissions up front, before any preparation work is booked."""
        if submitted_policy_version is None:
            return
        with self._state_lock:
            active = self.slag_gate.active_policy_version
            committed = self.db.get_latest_version().policy_version
        live = max(active, committed)
        if submitted_policy_version != live:
            raise StalePolicyVersionError(live, submitted_policy_version)

    def _sync_state_from_head(self) -> None:
        """Mirror the committed head into the diagnostic accumulator/gate views."""
        with self._state_lock:
            head = self.db.get_latest_version()
            self.accumulator.reset_for_epoch(head.policy_version, head.model_state)
            if head.policy_version > self.slag_gate.active_policy_version:
                self.slag_gate.advance_policy_version(head.policy_version)

    def current_status(self) -> dict[str, Any]:
        with self._state_lock:
            latest = self.db.get_latest_version()
            return {
                "latest_version": latest.to_dict(),
                "active_policy_version": self.slag_gate.active_policy_version,
                "pending_accumulator_lots": self.accumulator.pending_lot_count,
                "slag_holds_count": len(self.db.list_slag_holds()),
            }

    def _prepare_inputs(
        self,
        raw_lots: Sequence[Mapping[str, object] | SyngasLotRecord],
        window_policy: WindowPolicy,
        micro_batch_size: int,
    ) -> _PreparedBatch:
        reader_report = self.reader.filter_and_order(raw_lots, window_policy)
        slices = self.reader.slice_report(reader_report, micro_batch_size)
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
        if merged_stats is None:
            merged_stats = self.aligner.compute_anchor_stats([])
        # Alignment is training-target independent, so it is computed once here and
        # reused by every retry instead of being redone on each optimistic conflict.
        alignment_pack = self.aligner.align_lots(reader_report.active_lots, stats=merged_stats)
        aligned_packs = [
            self.aligner.align_lots(sl.active_lots, stats=merged_stats) for sl in slices
        ]
        return _PreparedBatch(
            reader_summary=reader_report.summary_dict(),
            alignment_summary=alignment_pack.to_summary(),
            raw_ledger=raw_ledger,
            slices=tuple(slices),
            merged_stats=merged_stats,
            digest=digest,
            aligned_packs=tuple(aligned_packs),
        )

    def _evaluate_under_policy(
        self, prepared: _PreparedBatch, policy_version: int,
    ) -> tuple[SlagAuditBatch, Any]:
        gate = SlagOutlierGateService(policy=self._gate_policy_for(policy_version))
        audit = gate.evaluate_ledger(prepared.raw_ledger, submitted_policy_version=policy_version)

        weighted_shards = [
            self.reducer.build_contributions(sl.active_lots, reactor_weights=audit.weight_map)
            for sl in prepared.slices
        ]
        weighted_ledger = self.reducer.merge_contribution_shards(weighted_shards)
        return audit, weighted_ledger

    def _step_for_head(
        self,
        prepared: _PreparedBatch,
        head: GasifierVersionRow,
        policy_version: int,
        audit: SlagAuditBatch,
    ) -> Any:
        grad_shards = (
            compute_grad_shard_for_state(
                head.model_state,
                self.accumulator.config,
                pack.rows,
                policy_version=policy_version,
                reactor_weights=audit.weight_map,
            )
            for pack in prepared.aligned_packs
        )
        return apply_grad_shards(
            head.model_state,
            self.accumulator.config,
            [s for s in grad_shards if s.lot_count > 0],
            expected_policy_version=policy_version,
        )

    def _response_body(
        self,
        prepared: _PreparedBatch,
        weighted_ledger: Any,
        audit: SlagAuditBatch,
        step_outcome: Any,
    ) -> dict[str, Any]:
        return {
            "reader": prepared.reader_summary,
            "alignment": prepared.alignment_summary,
            "ledger": weighted_ledger.to_dict(),
            "slag_gate": audit.to_dict(),
            "catalyst_step": step_outcome.to_dict(),
        }

    def _replay_response(
        self, batch_key: str, receipt: Mapping[str, Any], version_payload: Mapping[str, Any],
    ) -> PipelineCommitResponse:
        body = dict(receipt)
        body["batch_key"] = batch_key
        body["idempotent_replay"] = True
        body["version"] = dict(version_payload)
        return PipelineCommitResponse(
            batch_key=batch_key,
            idempotent_replay=True,
            version_row=self._version_row_from_payload(version_payload),
            reader_summary=dict(receipt.get("reader", {})),
            alignment_summary=dict(receipt.get("alignment", {})),
            ledger_summary=dict(receipt.get("ledger", {})),
            slag_summary=dict(receipt.get("slag_gate", {})),
            step_summary=dict(receipt.get("catalyst_step", {})),
            stored_body=body,
        )

    @staticmethod
    def _version_row_from_payload(version_payload: Mapping[str, Any]) -> GasifierVersionRow:
        return GasifierVersionRow(
            version=int(version_payload["version"]),
            policy_version=int(version_payload["policy_version"]),
            batch_key=str(version_payload["batch_key"]),
            status=str(version_payload["status"]),
            weighted_lhv_kj_nm3=str(version_payload["weighted_lhv_kj_nm3"]),
            total_energy_kj=str(version_payload["total_energy_kj"]),
            total_flow_nm3=str(version_payload["total_flow_nm3"]),
            active_lot_count=int(version_payload["active_lot_count"]),
            model_state=CalorificModelState.from_dict(version_payload["model_state"]),
            created_at_ms=int(version_payload["created_at_ms"]),
            parent_version=int(version_payload["parent_version"]),
        )

    def _replay_from_record(
        self, batch_key: str, record: Any,
    ) -> PipelineCommitResponse | None:
        if not record.receipt_json:
            return None
        try:
            receipt = json.loads(record.receipt_json)
        except (TypeError, ValueError):
            return None
        if not isinstance(receipt, Mapping):
            return None
        # Prefer the frozen version snapshot stored at commit time so the replayed
        # receipt is byte-identical to the original (including its then-``active``
        # status); fall back to the live row for legacy records.
        version_payload = receipt.get("version")
        if not isinstance(version_payload, Mapping):
            version_row = self.db.get_version(record.version)
            if version_row is None:
                return None
            version_payload = version_row.to_dict()
        return self._replay_response(batch_key, receipt, version_payload)

    def commit_micro_batches(
        self,
        batch_key: str,
        raw_lots: Sequence[Mapping[str, object] | SyngasLotRecord],
        window_policy: WindowPolicy,
        submitted_policy_version: int | None = None,
        expected_version: int | None = None,
        micro_batch_size: int = 4,
    ) -> PipelineCommitResponse:
        prepared = self._prepare_inputs(raw_lots, window_policy, micro_batch_size)

        # Fast idempotent path: same batch key + same canonical payload returns the
        # originally committed receipt without creating a version. This holds across a
        # different micro-batch size, a shuffled retry, or an overlapping rollback that
        # has since advanced the policy epoch, so a retry of an already-booked batch is
        # never fenced out by a stale policy version.
        existing = self.db.get_batch_record(batch_key)
        if existing is not None:
            if existing.payload_digest != prepared.digest:
                raise IdempotencyMismatchError(batch_key, existing.payload_digest, prepared.digest)
            if existing.status != "committed":
                raise BatchNotActiveError(batch_key, existing.status)
            replay = self._replay_from_record(batch_key, existing)
            if replay is not None:
                return replay
            # Legacy row without a stored receipt: still a clean replay, no new version.
            version_row = self.db.get_version(existing.version)
            if version_row is not None:
                return PipelineCommitResponse(
                    batch_key=batch_key, idempotent_replay=True, version_row=version_row,
                    reader_summary=prepared.reader_summary, alignment_summary={},
                    ledger_summary={}, slag_summary={}, step_summary={},
                )

        # New postings must carry the live policy epoch; stale submissions are fenced
        # out before any checkpoint write.
        self._assert_live_policy(submitted_policy_version)

        attempts = 0
        with self._commit_lock:
            while True:
                head = self.db.get_latest_version()
                policy_ver = head.policy_version if submitted_policy_version is None else submitted_policy_version
                audit, weighted_ledger = self._evaluate_under_policy(prepared, policy_ver)
                step_outcome = self._step_for_head(prepared, head, policy_ver, audit)
                body = self._response_body(prepared, weighted_ledger, audit, step_outcome)

                commit_req = CommitBatchRequest(
                    batch_key=batch_key,
                    payload_digest=prepared.digest,
                    expected_version=head.version if expected_version is None else expected_version,
                    policy_version=policy_ver,
                    ledger=weighted_ledger,
                    model_state=step_outcome.new_state,
                    slag_audit=audit,
                    receipt=body,
                )
                try:
                    commit_res = self.db.commit_batch(commit_req)
                except VersionConflictError:
                    attempts += 1
                    if expected_version is not None or attempts >= MAX_COMMIT_RETRIES:
                        raise
                    # Another process advanced the head; re-base on it so the next
                    # posting continues from the last valid booking, not a stale parent.
                    continue
                except StalePolicyVersionError:
                    # An overlapping rollback/retraction bumped the policy epoch after we
                    # snapshotted the head. Re-read and recompute under the live epoch.
                    attempts += 1
                    if submitted_policy_version is not None or attempts >= MAX_COMMIT_RETRIES:
                        raise
                    continue

                if commit_res.idempotent_replay:
                    # Lost a narrow race to a duplicate of this same batch key; hand back
                    # the winner's committed receipt unchanged.
                    if commit_res.receipt is not None:
                        version_payload = commit_res.receipt.get("version")
                        if not isinstance(version_payload, Mapping):
                            version_payload = commit_res.version_row.to_dict()
                        self._sync_state_from_head()
                        return self._replay_response(batch_key, commit_res.receipt, version_payload)

                self._sync_state_from_head()
                return PipelineCommitResponse(
                    batch_key=batch_key,
                    idempotent_replay=commit_res.idempotent_replay,
                    version_row=commit_res.version_row,
                    reader_summary=prepared.reader_summary,
                    alignment_summary=prepared.alignment_summary,
                    ledger_summary=weighted_ledger.to_dict(),
                    slag_summary=audit.to_dict(),
                    step_summary=step_outcome.to_dict(),
                )

    def rollback_version(self, target_version: int, reason: str = "operator_rollback") -> RollbackReport:
        with self._commit_lock:
            report = self.db.rollback_to_version(target_version=target_version, reason=reason)
            with self._state_lock:
                self.accumulator.reset_for_epoch(report.new_policy_version, report.restored_model_state)
                if report.new_policy_version > self.slag_gate.active_policy_version:
                    self.slag_gate.advance_policy_version(report.new_policy_version)
            self._sync_state_from_head()
            return report

    def retract_batch(self, batch_key: str, reason: str = "late_reactor_retraction") -> RetractionLedgerReport:
        with self._commit_lock:
            report = self.db.retract_reactor_batch(batch_key=batch_key, reason=reason)
            with self._state_lock:
                self.accumulator.reset_for_epoch(report.new_policy_version, report.restored_model_state)
                if report.new_policy_version > self.slag_gate.active_policy_version:
                    self.slag_gate.advance_policy_version(report.new_policy_version)
            self._sync_state_from_head()
            return report

    def list_versions(self, limit: int = 50) -> list[dict[str, Any]]:
        return [row.to_dict() for row in self.db.list_versions(limit=limit)]
