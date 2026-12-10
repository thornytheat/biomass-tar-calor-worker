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


if __name__ == "__main__":
    unittest.main()
