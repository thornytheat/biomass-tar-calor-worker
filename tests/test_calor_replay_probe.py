from __future__ import annotations

import unittest

from biomass_tar_calor.calor_replay_probe import CalorReplayProbeService
from biomass_tar_calor.pipeline import GasifierCalorPipeline
from biomass_tar_calor.slag_outlier_gate.contracts import StalePolicyVersionError
from biomass_tar_calor.syngas_lot_reader.contracts import WindowPolicy


class TestCalorReplayProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = CalorReplayProbeService()
        self.lots = self.probe.generate_synthetic_lots(24, seed=9810)
        self.policy = WindowPolicy(
            window_start_ts=self.lots[0].observed_ts,
            window_cutoff_ts=self.lots[-1].observed_ts,
        )

    def test_six_topology_parity_is_exact_across_all_modes(self) -> None:
        report = self.probe.run_parity_probe(self.lots, self.policy, seed=31)
        self.assertTrue(report.all_invariant)
        self.assertEqual(len(report.scenarios), 6)
        self.assertLessEqual(report.max_weight_abs_diff, 1e-12)
        for scenario in report.scenarios:
            self.assertTrue(scenario.energy_exact_match)

    def test_tracemalloc_memory_probe_scales_linearly(self) -> None:
        mem = self.probe.run_memory_probe(sizes=(40, 120, 240))
        self.assertEqual(len(mem.samples), 3)
        self.assertTrue(mem.linear_scaling_ok)
        self.assertTrue(all(s.peak_bytes > 0 for s in mem.samples))

    def test_fault_replay_passes_all_invariants_and_isolations(self) -> None:
        report = self.probe.run_fault_replay(self.lots, self.policy)
        self.assertTrue(report.parity.all_invariant)
        self.assertTrue(report.stale_policy_rejected)
        self.assertTrue(report.late_retraction_exact)
        self.assertTrue(report.rollback_isolated_pending)
        self.assertTrue(report.idempotent_replay_verified)
        self.assertTrue(report.all_passed)

    def test_pipeline_rollback_isolates_slag_gate_and_accumulator_policy_epoch(self) -> None:
        pipe = GasifierCalorPipeline(db_path=":memory:")
        try:
            res1 = pipe.commit_micro_batches("p-b1", self.lots[:12], self.policy, micro_batch_size=3)
            self.assertEqual(res1.version_row.version, 1)
            rb = pipe.rollback_version(0, reason="verify_cross_module_fence")
            self.assertEqual(rb.new_policy_version, 2)
            self.assertEqual(pipe.slag_gate.active_policy_version, 2)
            self.assertEqual(pipe.accumulator.state.policy_version, 2)
            self.assertEqual(pipe.accumulator.pending_lot_count, 0)

            with self.assertRaises(StalePolicyVersionError):
                pipe.commit_micro_batches(
                    "p-stale",
                    self.lots[12:],
                    self.policy,
                    submitted_policy_version=1,
                )
        finally:
            pipe.close()

    def test_pipeline_retract_restores_weights_and_allows_fresh_epoch_commit(self) -> None:
        pipe = GasifierCalorPipeline(db_path=":memory:")
        try:
            r1 = pipe.commit_micro_batches("seq-1", self.lots[:12], self.policy)
            pipe.commit_micro_batches("seq-2", self.lots[12:], self.policy)
            ret = pipe.retract_batch("seq-2", reason="late_fault")
            self.assertEqual(ret.restored_model_state.weights, r1.version_row.model_state.weights)
            r3 = pipe.commit_micro_batches("seq-3", self.lots[12:], self.policy)
            self.assertEqual(r3.version_row.policy_version, ret.new_policy_version)
        finally:
            pipe.close()

    def test_synthetic_generator_is_deterministic_for_fixed_seed(self) -> None:
        a = self.probe.generate_synthetic_lots(10, seed=555)
        b = self.probe.generate_synthetic_lots(10, seed=555)
        self.assertEqual(a, b)

    def test_parity_probe_serialization_roundtrip_structure(self) -> None:
        report = self.probe.run_parity_probe(self.lots[:12], self.policy)
        payload = report.to_dict()
        self.assertEqual(payload["baseline_mode"], "full_batch")
        self.assertEqual(len(payload["scenarios"]), 6)

    def test_same_batch_retry_with_new_micro_batch_or_order_replays_without_rewind(self) -> None:
        pipe = GasifierCalorPipeline(db_path=":memory:")
        try:
            first = pipe.commit_micro_batches("r-1", self.lots[:12], self.policy, micro_batch_size=2)
            pipe.commit_micro_batches("r-2", self.lots[12:], self.policy, micro_batch_size=2)
            head = pipe.db.get_latest_version()
            versions_before = len(pipe.db.list_versions(limit=100))

            # Different micro-batch size, shuffled order, and a now-stale expected_version.
            replay = pipe.commit_micro_batches(
                "r-1", list(reversed(self.lots[:12])), self.policy,
                expected_version=0, micro_batch_size=7,
            )
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.version_row.version, first.version_row.version)
            self.assertEqual(replay.to_dict()["version"], first.to_dict()["version"])

            # The committed head and its model weights are untouched; no new version.
            self.assertEqual(pipe.db.get_latest_version(), head)
            self.assertEqual(len(pipe.db.list_versions(limit=100)), versions_before)
            self.assertEqual(pipe.accumulator.state.weights, head.model_state.weights)
            self.assertEqual(pipe.accumulator.state.step, head.model_state.step)

            # A later batch continues from the true head, not the replayed one.
            nxt = pipe.commit_micro_batches("r-3", self.lots[:6], self.policy)
            self.assertEqual(nxt.version_row.parent_version, head.version)
            self.assertEqual(nxt.version_row.model_state.step, head.model_state.step + 1)
        finally:
            pipe.close()

    def test_retraction_continues_from_last_valid_posting_not_stale_parent(self) -> None:
        pipe = GasifierCalorPipeline(db_path=":memory:")
        try:
            pipe.commit_micro_batches("nr-1", self.lots[0:8], self.policy)
            pipe.commit_micro_batches("nr-2", self.lots[8:16], self.policy)
            v3 = pipe.commit_micro_batches("nr-3", self.lots[16:24], self.policy)

            rep = pipe.retract_batch("nr-1")  # non-tail retraction
            self.assertEqual(rep.restored_model_state.weights, v3.version_row.model_state.weights)

            nxt = pipe.commit_micro_batches("nr-4", self.lots[0:8], self.policy)
            self.assertEqual(nxt.version_row.model_state.step, v3.version_row.model_state.step + 1)
        finally:
            pipe.close()

    def test_missing_vs_duplicate_retraction_are_distinct_at_pipeline_boundary(self) -> None:
        from biomass_tar_calor.gasifier_ckpt_db import (
            BatchAlreadyRetractedError,
            BatchNotFoundError,
        )

        pipe = GasifierCalorPipeline(db_path=":memory:")
        try:
            pipe.commit_micro_batches("ret-1", self.lots[:8], self.policy)
            pipe.retract_batch("ret-1")
            head = pipe.db.get_latest_version()
            with self.assertRaises(BatchAlreadyRetractedError):
                pipe.retract_batch("ret-1")
            with self.assertRaises(BatchNotFoundError):
                pipe.retract_batch("absent-key")
            self.assertEqual(pipe.db.get_latest_version(), head)
        finally:
            pipe.close()


class TestConcurrentCommits(unittest.TestCase):
    """Overlapping commit/rollback/retract must not cross-contaminate state."""

    def setUp(self) -> None:
        self.probe = CalorReplayProbeService()

    def _groups(self, count: int, per_group: int) -> list[tuple[str, list, WindowPolicy]]:
        groups = []
        for idx in range(count):
            lots = self.probe.generate_synthetic_lots(per_group, seed=700 + idx, base_ts=1733700000 + idx * 50000)
            groups.append((f"cg-{idx}", lots, WindowPolicy(lots[0].observed_ts, lots[-1].observed_ts)))
        return groups

    def test_parallel_independent_groups_leave_single_active_head_and_contiguous_chain(self) -> None:
        import threading

        groups = self._groups(6, 90)
        pipe = GasifierCalorPipeline(db_path=":memory:")
        errors: list[BaseException] = []

        def run(item: tuple[str, list, WindowPolicy]) -> None:
            key, lots, policy = item
            try:
                pipe.commit_micro_batches(key, lots, policy, micro_batch_size=6)
            except BaseException as exc:  # noqa: BLE001 - surfaced below
                errors.append(exc)

        try:
            threads = [threading.Thread(target=run, args=(g,)) for g in groups]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            versions = pipe.db.list_versions(limit=100)
            active = [v for v in versions if v.status == "active"]
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0].version, len(versions) - 1)

            # Every committed batch advanced the model by exactly one step from its
            # predecessor: no lost update, no duplicate step, no rewound weights.
            heads = [v for v in versions if v.batch_key.startswith("cg-")]
            heads.sort(key=lambda v: v.version)
            for prev, nxt in zip(heads, heads[1:]):
                self.assertEqual(nxt.model_state.step, prev.model_state.step + 1)
                self.assertEqual(nxt.parent_version, prev.version)
        finally:
            pipe.close()

    def test_commit_overlapping_rollback_rebases_and_never_publishes_stale_weights(self) -> None:
        import threading
        import time

        groups = self._groups(5, 80)
        pipe = GasifierCalorPipeline(db_path=":memory:")
        try:
            for key, lots, policy in groups[:2]:
                pipe.commit_micro_batches(key, lots, policy, micro_batch_size=4)
            base_head = pipe.db.get_latest_version()

            errors: list[BaseException] = []

            def rollback() -> None:
                time.sleep(0.001)
                try:
                    pipe.rollback_version(base_head.parent_version + 1, reason="overlap")
                except BaseException as exc:  # noqa: BLE001
                    errors.append(("rollback", exc))

            def commit(item: tuple[str, list, WindowPolicy]) -> None:
                key, lots, policy = item
                try:
                    pipe.commit_micro_batches(key, lots, policy, micro_batch_size=4)
                except BaseException as exc:  # noqa: BLE001
                    errors.append((key, exc))

            threads = [threading.Thread(target=rollback)] + [
                threading.Thread(target=commit, args=(g,)) for g in groups[2:]
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            versions = pipe.db.list_versions(limit=100)
            active = [v for v in versions if v.status == "active"]
            self.assertEqual(len(active), 1)
            # The active head is the last written row and carries the latest policy epoch.
            self.assertEqual(active[0].version, max(v.version for v in versions))
            self.assertGreaterEqual(active[0].policy_version, base_head.policy_version + 1)
            self.assertEqual(pipe.accumulator.state.policy_version, active[0].policy_version)
            self.assertEqual(pipe.slag_gate.active_policy_version, active[0].policy_version)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
