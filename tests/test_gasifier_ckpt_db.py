from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from dataclasses import replace

from biomass_tar_calor.catalyst_step_acc.contracts import CalorificModelState
from biomass_tar_calor.gasifier_ckpt_db import (
    BatchAlreadyRetractedError,
    BatchNotFoundError,
    CommitBatchRequest,
    GasifierCkptDbService,
    IdempotencyMismatchError,
    VersionConflictError,
)
from biomass_tar_calor.reactor_shard_sum import ReactorShardSumService
from biomass_tar_calor.slag_outlier_gate import SlagOutlierGateService
from biomass_tar_calor.syngas_lot_reader.contracts import SyngasLotRecord


class TestGasifierCkptDb(unittest.TestCase):
    def setUp(self) -> None:
        self.db = GasifierCkptDbService(":memory:")
        self.reducer = ReactorShardSumService()
        self.gate = SlagOutlierGateService()

    def tearDown(self) -> None:
        self.db.close()

    def _request(
        self,
        batch_key: str,
        digest: str,
        expected_version: int,
        policy_version: int = 1,
        step: int = 1,
        include_slag: bool = False,
    ) -> CommitBatchRequest:
        lots = [
            SyngasLotRecord(
                lot_id=f"{batch_key}-1",
                reactor_id="GF-A1",
                observed_ts=1733703000,
                co_frac=21.5,
                h2_frac=16.5,
                ch4_frac=3.4,
                bed_temp_c=848.0,
                tar_load_g_nm3=1.6,
                lhv_kj_nm3=5520.0,
                flow_nm3_h=150.0,
            ),
            SyngasLotRecord(
                lot_id=f"{batch_key}-2",
                reactor_id="GF-B2",
                observed_ts=1733703100,
                co_frac=22.0,
                h2_frac=17.0,
                ch4_frac=3.6,
                bed_temp_c=852.0,
                tar_load_g_nm3=1.4,
                lhv_kj_nm3=5610.0,
                flow_nm3_h=155.0,
            ),
        ]
        if include_slag:
            lots.append(
                SyngasLotRecord(
                    lot_id=f"{batch_key}-3",
                    reactor_id="GF-D4",
                    observed_ts=1733703200,
                    co_frac=14.0,
                    h2_frac=10.0,
                    ch4_frac=1.9,
                    bed_temp_c=690.0,
                    tar_load_g_nm3=23.0,
                    lhv_kj_nm3=3500.0,
                    flow_nm3_h=110.0,
                )
            )
        ledger = self.reducer.reduce_lots(lots)
        gate = SlagOutlierGateService()
        gate.advance_policy_version(policy_version)
        audit = gate.evaluate_ledger(ledger, submitted_policy_version=policy_version)
        state = CalorificModelState(
            step=step,
            policy_version=policy_version,
            weights=(0.16 + 0.01 * step, 0.12, 0.08, 0.05),
            bias=1.01,
        )
        return CommitBatchRequest(
            batch_key=batch_key,
            payload_digest=digest,
            expected_version=expected_version,
            policy_version=policy_version,
            ledger=ledger,
            model_state=state,
            slag_audit=audit,
        )

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        r1 = self.db.commit_batch(self._request("b-1", "dig-1", expected_version=0))
        self.assertEqual(r1.version_row.version, 1)
        with self.assertRaises(VersionConflictError) as ctx:
            self.db.commit_batch(self._request("b-2", "dig-2", expected_version=0))
        self.assertEqual(ctx.exception.actual_version, 1)

    def test_idempotent_batch_key_replays_cleanly_and_blocks_digest_mismatch(self) -> None:
        req = self._request("b-idem", "sha-aaa", expected_version=0)
        first = self.db.commit_batch(req)
        second = self.db.commit_batch(req)
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(second.idempotent_replay)
        self.assertEqual(first.version_row.version, second.version_row.version)

        conflicting = self._request("b-idem", "sha-bbb", expected_version=1)
        with self.assertRaises(IdempotencyMismatchError):
            self.db.commit_batch(conflicting)

    def test_rollback_restores_target_state_and_advances_policy_version(self) -> None:
        v1 = self.db.commit_batch(self._request("b-1", "d1", expected_version=0, step=1))
        self.db.commit_batch(self._request("b-2", "d2", expected_version=1, step=2))
        rb = self.db.rollback_to_version(target_version=1, reason="drift_detected")

        self.assertEqual(rb.rolled_back_to_version, 1)
        self.assertEqual(rb.new_checkpoint_version, 3)
        self.assertEqual(rb.new_policy_version, 2)
        self.assertEqual(rb.restored_model_state.weights, v1.version_row.model_state.weights)
        self.assertEqual(rb.invalidated_batch_keys, ("b-2",))

        rec = self.db.get_batch_record("b-2")
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec.status, "rolled_back")

    def test_late_reactor_retraction_restores_parent_and_marks_batch_retracted(self) -> None:
        v1 = self.db.commit_batch(self._request("b-1", "d1", expected_version=0, step=1))
        self.db.commit_batch(self._request("b-late", "d2", expected_version=1, step=2))

        rep = self.db.retract_reactor_batch("b-late", reason="analyzer_recalibration")
        self.assertEqual(rep.retracted_batch_key, "b-late")
        self.assertEqual(rep.new_policy_version, 2)
        self.assertEqual(rep.restored_model_state.weights, v1.version_row.model_state.weights)
        self.assertEqual(len(rep.retracted_lot_keys), 2)

        rec = self.db.get_batch_record("b-late")
        assert rec is not None
        self.assertEqual(rec.status, "retracted")

    def test_slag_holds_persisted_for_quarantined_reactors(self) -> None:
        res = self.db.commit_batch(self._request("b-slag", "d-slag", expected_version=0, include_slag=True))
        holds = self.db.list_slag_holds(version=res.version_row.version)
        self.assertEqual(len(holds), 1)
        self.assertEqual(holds[0].reactor_id, "GF-D4")
        self.assertTrue(holds[0].quarantined)

    def test_wal_file_backed_database_persistence_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "gasifier_wal.sqlite3")
            db1 = GasifierCkptDbService(db_file)
            try:
                db1.commit_batch(self._request("wal-b1", "wal-d1", expected_version=0))
            finally:
                db1.close()

            db2 = GasifierCkptDbService(db_file)
            try:
                latest = db2.get_latest_version()
                self.assertEqual(latest.version, 1)
                self.assertEqual(latest.batch_key, "wal-b1")
            finally:
                db2.close()

    def test_double_retraction_or_missing_version_raises_value_error(self) -> None:
        self.db.commit_batch(self._request("b-once", "d-once", expected_version=0))
        self.db.retract_reactor_batch("b-once")
        with self.assertRaises(ValueError):
            self.db.retract_reactor_batch("b-once")
        with self.assertRaises(ValueError):
            self.db.rollback_to_version(99)

    def test_missing_and_duplicate_retraction_raise_distinct_errors_without_mutation(self) -> None:
        self.db.commit_batch(self._request("b-dup", "d-dup", expected_version=0))
        self.db.retract_reactor_batch("b-dup")
        head_before = self.db.get_latest_version()
        versions_before = len(self.db.list_versions(limit=100))

        with self.assertRaises(BatchNotFoundError) as missing:
            self.db.retract_reactor_batch("never-seen")
        with self.assertRaises(BatchAlreadyRetractedError) as duplicate:
            self.db.retract_reactor_batch("b-dup")

        self.assertNotEqual(type(missing.exception), type(duplicate.exception))
        self.assertEqual(missing.exception.code, "BatchNotFoundError")
        self.assertEqual(duplicate.exception.code, "BatchAlreadyRetractedError")
        # Neither failed retraction rewrote the active checkpoint.
        self.assertEqual(self.db.get_latest_version(), head_before)
        self.assertEqual(len(self.db.list_versions(limit=100)), versions_before)
        self.assertEqual(
            [row.version for row in self.db.list_versions(limit=100) if row.status == "active"],
            [head_before.version],
        )

    def test_non_tail_retraction_keeps_newest_valid_posting(self) -> None:
        self.db.commit_batch(self._request("b-1", "d1", expected_version=0, step=1))
        self.db.commit_batch(self._request("b-2", "d2", expected_version=1, step=2))
        v3 = self.db.commit_batch(self._request("b-3", "d3", expected_version=2, step=3))

        rep = self.db.retract_reactor_batch("b-1", reason="late_fault")
        # Retracting a non-tail batch must not rewind the head to b-1's parent (genesis).
        self.assertEqual(rep.restored_model_state.weights, v3.version_row.model_state.weights)
        self.assertEqual(rep.restored_model_state.step, v3.version_row.model_state.step)

    def test_replay_returns_stored_receipt_and_never_new_version(self) -> None:
        req = replace(self._request("b-receipt", "d-r", expected_version=0), receipt={"marker": "orig"})
        first = self.db.commit_batch(req)
        self.db.commit_batch(self._request("b-next", "d-n", expected_version=1, step=2))
        # A replay with a stale expected_version still returns the stored receipt.
        replay_req = replace(req, expected_version=0)
        replay = self.db.commit_batch(replay_req)
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(replay.version_row.version, first.version_row.version)
        self.assertEqual(replay.receipt["marker"], "orig")
        self.assertEqual(len(self.db.list_versions(limit=100)), 3)


if __name__ == "__main__":
    unittest.main()
