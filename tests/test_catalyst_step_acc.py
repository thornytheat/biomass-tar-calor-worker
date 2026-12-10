from __future__ import annotations

import math
import unittest

from biomass_tar_calor.catalyst_step_acc import (
    AccumulatorConfig,
    CalorificModelState,
    CatalystStepAccService,
    PolicyFenceError,
)
from biomass_tar_calor.tar_caloric_align.contracts import AlignedFeatureRow


class TestCatalystStepAcc(unittest.TestCase):
    def _row(
        self,
        lot_id: str,
        reactor_id: str,
        feats: tuple[float, float, float, float],
        lhv: float,
        flow: float = 150.0,
        ts: int = 1733703000,
    ) -> AlignedFeatureRow:
        return AlignedFeatureRow(
            lot_id=lot_id,
            reactor_id=reactor_id,
            observed_ts=ts,
            standardized_features=feats,
            tar_confidence=0.25,
            lhv_kj_nm3=lhv,
            flow_nm3_h=flow,
        )

    def test_micro_batch_accumulation_matches_full_batch_weights_exactly(self) -> None:
        rows = [
            self._row("L1", "GF-A1", (-1.1, -0.8, -0.5, -0.9), 5200.0, 140.0, ts=1001),
            self._row("L2", "GF-A1", (-0.3, -0.2, 0.1, -0.2), 5450.0, 152.0, ts=1002),
            self._row("L3", "GF-B2", (0.4, 0.5, 0.3, 0.4), 5680.0, 160.0, ts=1003),
            self._row("L4", "GF-C3", (1.0, 0.9, 0.7, 0.8), 5890.0, 148.0, ts=1004),
        ]
        init = CalorificModelState(step=0, policy_version=1, weights=(0.15, 0.12, 0.08, 0.05), bias=1.0)
        full_acc = CatalystStepAccService(initial_state=init)
        full_acc.accumulate_shard(full_acc.compute_grad_shard(rows, policy_version=1))
        full_out = full_acc.finalize_step(expected_policy_version=1)

        micro_acc = CatalystStepAccService(initial_state=init)
        for item in reversed(rows):
            micro_acc.accumulate_shard(micro_acc.compute_grad_shard([item], policy_version=1))
        micro_out = micro_acc.finalize_step(expected_policy_version=1)

        self.assertEqual(full_out.new_state.weights, micro_out.new_state.weights)
        self.assertEqual(full_out.new_state.bias, micro_out.new_state.bias)
        self.assertAlmostEqual(full_out.mean_loss, micro_out.mean_loss, places=12)

    def test_l2_gradient_norm_cap_clips_extreme_residual_spike(self) -> None:
        cfg = AccumulatorConfig(max_grad_norm=1.25, base_learning_rate=0.1)
        acc = CatalystStepAccService(config=cfg)
        spike_row = self._row("SPIKE", "GF-A1", (3.0, -2.5, 4.0, 2.0), 95000.0, 180.0)
        acc.accumulate_shard(acc.compute_grad_shard([spike_row], policy_version=1))
        out = acc.finalize_step(expected_policy_version=1)
        self.assertTrue(out.was_clipped)
        self.assertGreater(out.raw_grad_norm, 1.25)
        self.assertAlmostEqual(out.clipped_grad_norm, 1.25, places=9)
        self.assertTrue(all(math.isfinite(w) for w in out.new_state.weights))

    def test_catalyst_aging_decay_schedule_reduces_effective_lr(self) -> None:
        cfg = AccumulatorConfig(base_learning_rate=0.10, catalyst_aging_decay=0.25)
        acc = CatalystStepAccService(config=cfg)
        lr0 = acc.effective_learning_rate(0)
        lr2 = acc.effective_learning_rate(2)
        lr10 = acc.effective_learning_rate(10)
        self.assertAlmostEqual(lr0, 0.10, places=9)
        self.assertAlmostEqual(lr2, 0.10 / 1.5, places=9)
        self.assertLess(lr10, lr2)

    def test_policy_version_fencing_blocks_stale_shard_and_finalize(self) -> None:
        acc = CatalystStepAccService()
        acc.reset_for_epoch(new_policy_version=3)
        row = self._row("R1", "GF-A1", (0.2, 0.1, -0.1, 0.3), 5550.0)
        with self.assertRaises(PolicyFenceError):
            acc.compute_grad_shard([row], policy_version=2)

        valid_shard = acc.compute_grad_shard([row], policy_version=3)
        acc.accumulate_shard(valid_shard)
        with self.assertRaises(PolicyFenceError):
            acc.finalize_step(expected_policy_version=2)

    def test_reset_for_epoch_purges_pending_shards_cleanly(self) -> None:
        acc = CatalystStepAccService()
        row = self._row("P1", "GF-A1", (0.5, 0.5, 0.5, 0.5), 5700.0)
        shard = acc.compute_grad_shard([row], policy_version=1)
        acc.accumulate_shard(shard)
        self.assertEqual(acc.pending_lot_count, 1)

        acc.reset_for_epoch(new_policy_version=2)
        self.assertEqual(acc.pending_lot_count, 0)
        with self.assertRaises(PolicyFenceError):
            acc.accumulate_shard(shard)

    def test_quarantined_reactor_weight_zero_skips_gradient_contribution(self) -> None:
        acc = CatalystStepAccService()
        rows = [
            self._row("OK", "GF-A1", (0.5, 0.4, 0.2, 0.1), 5600.0),
            self._row("BAD", "GF-D4", (-5.0, -5.0, -5.0, -5.0), 1200.0),
        ]
        shard = acc.compute_grad_shard(rows, policy_version=1, reactor_weights={"GF-A1": 1.0, "GF-D4": 0.0})
        self.assertEqual(shard.lot_count, 1)
        self.assertEqual(shard.lot_keys, ("GF-A1:OK",))

    def test_duplicate_pending_lot_key_raises_value_error(self) -> None:
        acc = CatalystStepAccService()
        row = self._row("DUP", "GF-A1", (0.1, 0.2, 0.3, 0.4), 5500.0)
        shard = acc.compute_grad_shard([row], policy_version=1)
        acc.accumulate_shard(shard)
        with self.assertRaises(ValueError):
            acc.accumulate_shard(shard)


if __name__ == "__main__":
    unittest.main()
