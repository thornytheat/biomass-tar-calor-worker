from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from biomass_tar_calor.catalyst_step_acc.contracts import CalorificModelState
from biomass_tar_calor.reactor_shard_sum.contracts import QuantizedEnergyLedger
from biomass_tar_calor.slag_outlier_gate.contracts import SlagAuditBatch


class VersionConflictError(RuntimeError):
    """Raised on optimistic lock version mismatch during checkpoint commit."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock conflict: expected version {expected_version}, found {actual_version}"
        )


class IdempotencyMismatchError(ValueError):
    """Raised when an existing batch_key is re-submitted with a different payload digest."""

    def __init__(self, batch_key: str, existing_digest: str, submitted_digest: str) -> None:
        self.batch_key = batch_key
        self.existing_digest = existing_digest
        self.submitted_digest = submitted_digest
        super().__init__(
            f"Batch key '{batch_key}' already committed with digest {existing_digest[:12]}, "
            f"cannot overwrite with {submitted_digest[:12]}"
        )


class RetractionError(ValueError):
    """Base class for retraction failures that must not mutate the active checkpoint."""

    code = "RetractionError"

    def __init__(self, batch_key: str) -> None:
        self.batch_key = batch_key
        super().__init__(f"Retraction of batch key '{batch_key}' failed: {self.code}")


class BatchNotFoundError(RetractionError):
    """Raised when a retraction targets a batch_key with no recorded commit."""

    code = "BatchNotFoundError"

    def __init__(self, batch_key: str) -> None:
        super().__init__(batch_key)
        self.args = (f"Batch key '{batch_key}' not found; nothing to retract",)


class BatchAlreadyRetractedError(RetractionError):
    """Raised when a batch_key is retracted twice; the second retraction is a no-op error."""

    code = "BatchAlreadyRetractedError"

    def __init__(self, batch_key: str, status: str = "retracted") -> None:
        self.status = status
        super().__init__(batch_key)
        self.args = (f"Batch key '{batch_key}' is already '{status}'; duplicate retraction refused",)


class BatchNotRetractableError(RetractionError):
    """Raised when a rolled-back (already invalidated) batch_key is retracted."""

    code = "BatchNotRetractableError"

    def __init__(self, batch_key: str, status: str) -> None:
        self.status = status
        super().__init__(batch_key)
        self.args = (
            f"Batch key '{batch_key}' is '{status}' and cannot be retracted; "
            "only committed batches are retractable",
        )


class BatchNotActiveError(ValueError):
    """Raised when a retracted/rolled-back batch key is replayed as if still committed."""

    code = "BatchNotActiveError"

    def __init__(self, batch_key: str, status: str) -> None:
        self.batch_key = batch_key
        self.status = status
        super().__init__(
            f"Batch key '{batch_key}' is '{status}', not committed; "
            "it cannot be replayed idempotently"
        )


@dataclass(frozen=True)
class CommitBatchRequest:
    batch_key: str
    payload_digest: str
    expected_version: int
    policy_version: int
    ledger: QuantizedEnergyLedger
    model_state: CalorificModelState
    slag_audit: SlagAuditBatch
    # Optional JSON-safe template of the caller's receipt (reader/alignment/slag/step
    # diagnostics, without the version row). Persisted with the batch so an idempotent
    # replay can hand back the original receipt even when a different micro-batch size
    # or lot ordering is used and later commits have advanced the ledger.
    receipt: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class GasifierVersionRow:
    version: int
    policy_version: int
    batch_key: str
    status: str
    weighted_lhv_kj_nm3: str
    total_energy_kj: str
    total_flow_nm3: str
    active_lot_count: int
    model_state: CalorificModelState
    created_at_ms: int
    parent_version: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "policy_version": self.policy_version,
            "batch_key": self.batch_key,
            "status": self.status,
            "weighted_lhv_kj_nm3": self.weighted_lhv_kj_nm3,
            "total_energy_kj": self.total_energy_kj,
            "total_flow_nm3": self.total_flow_nm3,
            "active_lot_count": self.active_lot_count,
            "model_state": self.model_state.to_dict(),
            "created_at_ms": self.created_at_ms,
            "parent_version": self.parent_version,
        }


@dataclass(frozen=True)
class ReactorBatchRecord:
    batch_key: str
    version: int
    policy_version: int
    payload_digest: str
    status: str
    lot_keys: tuple[str, ...]
    retract_reason: str | None = None
    receipt_json: str | None = None


@dataclass(frozen=True)
class SlagHoldRecord:
    hold_id: int
    version: int
    reactor_id: str
    policy_version: int
    attenuation_weight: float
    quarantined: bool
    reason: str


@dataclass(frozen=True)
class CommitBatchResult:
    version_row: GasifierVersionRow
    idempotent_replay: bool
    receipt: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class RollbackReport:
    rolled_back_to_version: int
    new_checkpoint_version: int
    new_policy_version: int
    restored_model_state: CalorificModelState
    invalidated_batch_keys: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rolled_back_to_version": self.rolled_back_to_version,
            "new_checkpoint_version": self.new_checkpoint_version,
            "new_policy_version": self.new_policy_version,
            "restored_model_state": self.restored_model_state.to_dict(),
            "invalidated_batch_keys": list(self.invalidated_batch_keys),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RetractionLedgerReport:
    retracted_batch_key: str
    new_checkpoint_version: int
    new_policy_version: int
    restored_model_state: CalorificModelState
    retracted_lot_keys: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "retracted_batch_key": self.retracted_batch_key,
            "new_checkpoint_version": self.new_checkpoint_version,
            "new_policy_version": self.new_policy_version,
            "restored_model_state": self.restored_model_state.to_dict(),
            "retracted_lot_keys": list(self.retracted_lot_keys),
            "reason": self.reason,
        }
