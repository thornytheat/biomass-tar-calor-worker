from __future__ import annotations

import json
import sqlite3
import threading
import time

from biomass_tar_calor.catalyst_step_acc.contracts import CalorificModelState
from biomass_tar_calor.slag_outlier_gate.contracts import StalePolicyVersionError
from biomass_tar_calor.gasifier_ckpt_db.contracts import (
    BatchAlreadyRetractedError,
    BatchNotFoundError,
    BatchNotRetractableError,
    CommitBatchRequest,
    CommitBatchResult,
    GasifierVersionRow,
    IdempotencyMismatchError,
    ReactorBatchRecord,
    RetractionLedgerReport,
    RollbackReport,
    SlagHoldRecord,
    VersionConflictError,
    BatchNotActiveError,
)

SCHEMA_STMTS = (
    "CREATE TABLE IF NOT EXISTS gasifier_versions ("
    "version INTEGER PRIMARY KEY, policy_version INTEGER NOT NULL, batch_key TEXT NOT NULL, "
    "status TEXT NOT NULL, weighted_lhv_kj_nm3 TEXT NOT NULL, total_energy_kj TEXT NOT NULL, "
    "total_flow_nm3 TEXT NOT NULL, active_lot_count INTEGER NOT NULL, model_state_json TEXT NOT NULL, "
    "created_at_ms INTEGER NOT NULL, parent_version INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS reactor_batches ("
    "batch_key TEXT PRIMARY KEY, version INTEGER NOT NULL, policy_version INTEGER NOT NULL, "
    "payload_digest TEXT NOT NULL, status TEXT NOT NULL, lot_keys_json TEXT NOT NULL, "
    "retract_reason TEXT, receipt_json TEXT, "
    "FOREIGN KEY (version) REFERENCES gasifier_versions(version))",
    "CREATE TABLE IF NOT EXISTS slag_holds ("
    "hold_id INTEGER PRIMARY KEY AUTOINCREMENT, version INTEGER NOT NULL, reactor_id TEXT NOT NULL, "
    "policy_version INTEGER NOT NULL, attenuation_weight REAL NOT NULL, quarantined INTEGER NOT NULL, "
    "reason TEXT NOT NULL, FOREIGN KEY (version) REFERENCES gasifier_versions(version))",
)

# Backward-compatible column additions for databases created before receipt persistence.
MIGRATION_COLUMNS = (
    ("reactor_batches", "receipt_json", "TEXT"),
)

INSERT_VERSION_SQL = (
    "INSERT INTO gasifier_versions (version, policy_version, batch_key, status, "
    "weighted_lhv_kj_nm3, total_energy_kj, total_flow_nm3, active_lot_count, "
    "model_state_json, created_at_ms, parent_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)


class GasifierCkptDbService:
    """SQLite WAL checkpoint ledger with BEGIN IMMEDIATE locking, idempotency, and rollback.

    Invariants enforced inside every mutation transaction:

    * exactly one ``active`` row in ``gasifier_versions`` after the transaction;
    * idempotent replay returns the *committed* receipt of the original batch and never
      creates a new version;
    * retraction errors (missing / duplicate) are distinct typed errors and leave the
      active checkpoint byte-for-byte untouched;
    * retraction of a non-tail batch keeps the newest still-valid posting instead of
      rewinding the head to a stale parent snapshot.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self._init_schema()

    def _configure_connection(self) -> None:
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON")
        if self._db_path != ":memory:":
            cur.execute("PRAGMA journal_mode = WAL")
            cur.execute("PRAGMA synchronous = NORMAL")
        cur.execute("PRAGMA busy_timeout = 5000")

    def _insert_version(
        self, version: int, policy_version: int, batch_key: str, status: str,
        lhv: str, energy: str, flow: str, active_count: int,
        state: CalorificModelState, parent_version: int,
    ) -> None:
        self._conn.execute(
            INSERT_VERSION_SQL,
            (
                version, policy_version, batch_key, status, lhv, energy, flow, active_count,
                json.dumps(state.to_dict(), sort_keys=True), int(time.time() * 1000), parent_version,
            ),
        )

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in SCHEMA_STMTS:
                    self._conn.execute(stmt)
                self._migrate_columns()
                if self._conn.execute("SELECT COUNT(*) AS cnt FROM gasifier_versions").fetchone()["cnt"] == 0:
                    genesis = CalorificModelState(step=0, policy_version=1, weights=(0.15, 0.12, 0.08, 0.05), bias=1.0)
                    self._insert_version(0, 1, "__genesis__", "active", "0.000000000", "0.000000000", "0.000000000", 0, genesis, 0)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _migrate_columns(self) -> None:
        for table, column, decl in MIGRATION_COLUMNS:
            existing = {str(r["name"]) for r in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if column not in existing:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_version(self, row: sqlite3.Row) -> GasifierVersionRow:
        return GasifierVersionRow(
            version=int(row["version"]),
            policy_version=int(row["policy_version"]),
            batch_key=str(row["batch_key"]),
            status=str(row["status"]),
            weighted_lhv_kj_nm3=str(row["weighted_lhv_kj_nm3"]),
            total_energy_kj=str(row["total_energy_kj"]),
            total_flow_nm3=str(row["total_flow_nm3"]),
            active_lot_count=int(row["active_lot_count"]),
            model_state=CalorificModelState.from_dict(json.loads(row["model_state_json"])),
            created_at_ms=int(row["created_at_ms"]),
            parent_version=int(row["parent_version"]),
        )

    def get_latest_version(self) -> GasifierVersionRow:
        with self._lock:
            row = self._conn.execute("SELECT * FROM gasifier_versions ORDER BY version DESC LIMIT 1").fetchone()
            return self._row_to_version(row)

    def get_version(self, version: int) -> GasifierVersionRow | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM gasifier_versions WHERE version = ?", (version,)).fetchone()
            return None if row is None else self._row_to_version(row)

    def list_versions(self, limit: int = 50) -> list[GasifierVersionRow]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM gasifier_versions ORDER BY version ASC LIMIT ?", (limit,)).fetchall()
            return [self._row_to_version(r) for r in rows]

    def list_slag_holds(self, version: int | None = None) -> list[SlagHoldRecord]:
        with self._lock:
            if version is None:
                rows = self._conn.execute("SELECT * FROM slag_holds ORDER BY hold_id ASC").fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM slag_holds WHERE version = ? ORDER BY hold_id ASC", (version,)).fetchall()
            return [
                SlagHoldRecord(
                    hold_id=int(r["hold_id"]), version=int(r["version"]), reactor_id=str(r["reactor_id"]),
                    policy_version=int(r["policy_version"]), attenuation_weight=float(r["attenuation_weight"]),
                    quarantined=bool(r["quarantined"]), reason=str(r["reason"]),
                )
                for r in rows
            ]

    def get_batch_record(self, batch_key: str) -> ReactorBatchRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM reactor_batches WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is None:
                return None
            return ReactorBatchRecord(
                batch_key=str(row["batch_key"]), version=int(row["version"]),
                policy_version=int(row["policy_version"]), payload_digest=str(row["payload_digest"]),
                status=str(row["status"]), lot_keys=tuple(json.loads(row["lot_keys_json"])),
                retract_reason=row["retract_reason"], receipt_json=row["receipt_json"],
            )

    def _load_receipt(self, existing: sqlite3.Row) -> dict[str, object] | None:
        raw = existing["receipt_json"]
        if not raw:
            return None
        try:
            payload = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def _supersede_active(self) -> None:
        self._conn.execute("UPDATE gasifier_versions SET status = 'superseded' WHERE status = 'active'")

    def commit_batch(self, request: CommitBatchRequest) -> CommitBatchResult:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM reactor_batches WHERE batch_key = ?", (request.batch_key,)).fetchone()
                if existing is not None:
                    if str(existing["payload_digest"]) != request.payload_digest:
                        raise IdempotencyMismatchError(request.batch_key, str(existing["payload_digest"]), request.payload_digest)
                    if str(existing["status"]) != "committed":
                        raise BatchNotActiveError(request.batch_key, str(existing["status"]))
                    ver_row = self._conn.execute("SELECT * FROM gasifier_versions WHERE version = ?", (int(existing["version"]),)).fetchone()
                    self._conn.execute("COMMIT")
                    return CommitBatchResult(
                        version_row=self._row_to_version(ver_row),
                        idempotent_replay=True,
                        receipt=self._load_receipt(existing),
                    )

                latest = self._conn.execute("SELECT * FROM gasifier_versions ORDER BY version DESC LIMIT 1").fetchone()
                current_version = int(latest["version"])
                if request.policy_version < int(latest["policy_version"]):
                    # A rollback/retraction from another writer advanced the policy epoch;
                    # a submission computed under the old epoch must be recomputed, never
                    # booked against the new head.
                    raise StalePolicyVersionError(int(latest["policy_version"]), request.policy_version)
                if request.expected_version != current_version:
                    raise VersionConflictError(request.expected_version, current_version)

                next_version = current_version + 1
                self._supersede_active()
                self._insert_version(
                    next_version, request.policy_version, request.batch_key, "active",
                    str(request.ledger.weighted_lhv_kj_nm3), str(request.ledger.total_energy_kj),
                    str(request.ledger.total_flow_nm3), request.ledger.active_lot_count,
                    request.model_state, current_version,
                )
                inserted_row = self._conn.execute(
                    "SELECT * FROM gasifier_versions WHERE version = ?", (next_version,)
                ).fetchone()
                # Freeze the full receipt, including this commit's version payload, so a
                # later idempotent replay hands back the original response verbatim even
                # if the live row's status has since been superseded.
                receipt_json = None
                if request.receipt is not None:
                    stored = dict(request.receipt)
                    stored["version"] = self._row_to_version(inserted_row).to_dict()
                    receipt_json = json.dumps(stored, sort_keys=True)
                self._conn.execute(
                    "INSERT INTO reactor_batches (batch_key, version, policy_version, payload_digest, status, lot_keys_json, retract_reason, receipt_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        request.batch_key, next_version, request.policy_version, request.payload_digest,
                        "committed", json.dumps(list(request.ledger.lot_keys)), None, receipt_json,
                    ),
                )
                for decision in request.slag_audit.decisions:
                    if decision.quarantined or decision.attenuation_weight < 1.0:
                        self._conn.execute(
                            "INSERT INTO slag_holds (version, reactor_id, policy_version, attenuation_weight, quarantined, reason) VALUES (?, ?, ?, ?, ?, ?)",
                            (next_version, decision.reactor_id, decision.policy_version, decision.attenuation_weight, 1 if decision.quarantined else 0, decision.reason),
                        )
                inserted = self._conn.execute("SELECT * FROM gasifier_versions WHERE version = ?", (next_version,)).fetchone()
                self._conn.execute("COMMIT")
                return CommitBatchResult(version_row=self._row_to_version(inserted), idempotent_replay=False)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_version(self, target_version: int, reason: str = "operator_rollback") -> RollbackReport:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target_row = self._conn.execute("SELECT * FROM gasifier_versions WHERE version = ?", (target_version,)).fetchone()
                if target_row is None:
                    raise ValueError(f"Target checkpoint version {target_version} does not exist")
                latest = self._conn.execute("SELECT * FROM gasifier_versions ORDER BY version DESC LIMIT 1").fetchone()
                next_version = int(latest["version"]) + 1
                next_policy = max(int(latest["policy_version"]), int(target_row["policy_version"])) + 1

                inv_rows = self._conn.execute(
                    "SELECT batch_key FROM reactor_batches WHERE version > ? AND status = 'committed' ORDER BY version ASC",
                    (target_version,),
                ).fetchall()
                invalidated_keys = tuple(str(r["batch_key"]) for r in inv_rows)
                self._conn.execute(
                    "UPDATE reactor_batches SET status = 'rolled_back', retract_reason = ? WHERE version > ? AND status = 'committed'",
                    (reason, target_version),
                )
                self._conn.execute("UPDATE gasifier_versions SET status = 'superseded' WHERE version > ? AND status = 'active'", (target_version,))

                target_state = CalorificModelState.from_dict(json.loads(target_row["model_state_json"]))
                restored = CalorificModelState(step=target_state.step, policy_version=next_policy, weights=target_state.weights, bias=target_state.bias)
                self._supersede_active()
                self._insert_version(
                    next_version, next_policy, f"__rollback_to_v{target_version}__", "active",
                    str(target_row["weighted_lhv_kj_nm3"]), str(target_row["total_energy_kj"]),
                    str(target_row["total_flow_nm3"]), int(target_row["active_lot_count"]),
                    restored, target_version,
                )
                self._conn.execute("COMMIT")
                return RollbackReport(
                    rolled_back_to_version=target_version, new_checkpoint_version=next_version,
                    new_policy_version=next_policy, restored_model_state=restored,
                    invalidated_batch_keys=invalidated_keys, reason=reason,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_reactor_batch(
        self,
        batch_key: str,
        reason: str = "late_reactor_retraction",
        *,
        expected_latest_version: int | None = None,
    ) -> RetractionLedgerReport:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                batch_row = self._conn.execute("SELECT * FROM reactor_batches WHERE batch_key = ?", (batch_key,)).fetchone()
                if batch_row is None:
                    raise BatchNotFoundError(batch_key)
                status = str(batch_row["status"])
                if status == "retracted":
                    raise BatchAlreadyRetractedError(batch_key, status)
                if status != "committed":
                    raise BatchNotRetractableError(batch_key, status)

                latest = self._conn.execute("SELECT * FROM gasifier_versions ORDER BY version DESC LIMIT 1").fetchone()
                latest_version = int(latest["version"])
                if expected_latest_version is not None and expected_latest_version != latest_version:
                    raise VersionConflictError(expected_latest_version, latest_version)

                ver_num = int(batch_row["version"])
                ver_row = self._conn.execute("SELECT * FROM gasifier_versions WHERE version = ?", (ver_num,)).fetchone()
                next_version = latest_version + 1
                next_policy = int(latest["policy_version"]) + 1

                # "Next batch continues from the last valid posting": if later batches
                # were already booked on top of this one, carry the current head forward
                # instead of rewinding to a stale parent. When this batch is the newest
                # committed one, restore its parent snapshot (the exact pre-batch state).
                later_committed = self._conn.execute(
                    "SELECT COUNT(*) AS cnt FROM reactor_batches WHERE version > ? AND status = 'committed'",
                    (ver_num,),
                ).fetchone()["cnt"]
                if int(later_committed) == 0:
                    survivor = self._conn.execute(
                        "SELECT * FROM gasifier_versions WHERE version = ?", (int(ver_row["parent_version"]),)
                    ).fetchone()
                else:
                    survivor = self._conn.execute(
                        "SELECT * FROM gasifier_versions ORDER BY version DESC LIMIT 1"
                    ).fetchone()
                if survivor is None:
                    survivor = ver_row

                self._conn.execute("UPDATE reactor_batches SET status = 'retracted', retract_reason = ? WHERE batch_key = ?", (reason, batch_key))
                self._conn.execute("UPDATE gasifier_versions SET status = 'retracted' WHERE version = ?", (ver_num,))

                survivor_state = CalorificModelState.from_dict(json.loads(survivor["model_state_json"]))
                restored = CalorificModelState(
                    step=survivor_state.step, policy_version=next_policy,
                    weights=survivor_state.weights, bias=survivor_state.bias,
                )
                self._supersede_active()
                self._insert_version(
                    next_version, next_policy, f"__retract_{batch_key}__", "active",
                    str(survivor["weighted_lhv_kj_nm3"]), str(survivor["total_energy_kj"]),
                    str(survivor["total_flow_nm3"]), int(survivor["active_lot_count"]),
                    restored, int(survivor["version"]),
                )
                retracted_lots = tuple(json.loads(batch_row["lot_keys_json"]))
                self._conn.execute("COMMIT")
                return RetractionLedgerReport(
                    retracted_batch_key=batch_key, new_checkpoint_version=next_version,
                    new_policy_version=next_policy, restored_model_state=restored,
                    retracted_lot_keys=retracted_lots, reason=reason,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
