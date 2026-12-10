from __future__ import annotations

import math
import unittest

from biomass_tar_calor.reactor_shard_sum import ReactorShardSumService
from biomass_tar_calor.slag_outlier_gate import (
    SlagGatePolicy,
    SlagOutlierGateService,
    StalePolicyVersionError,
)
from biomass_tar_calor.syngas_lot_reader.contracts import SyngasLotRecord


class TestSlagOutlierGate(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = ReactorShardSumService()
        self.gate = SlagOutlierGateService(SlagGatePolicy(policy_version=1))

    def _lot(
        self,
        lot_id: str,
        reactor_id: str,
        temp: float,
        tar: float,
        lhv: float,
    ) -> SyngasLotRecord:
        return SyngasLotRecord(
            lot_id=lot_id,
            reactor_id=reactor_id,
            observed_ts=1733703000,
            co_frac=21.0,
            h2_frac=16.5,
            ch4_frac=3.4,
            bed_temp_c=temp,
            tar_load_g_nm3=tar,
            lhv_kj_nm3=lhv,
            flow_nm3_h=150.0,
        )

    def test_slagging_reactor_is_quarantined_with_zero_weight(self) -> None:
        lots = [
            self._lot("A1", "GF-A1", 848.0, 1.5, 5520.0),
            self._lot("B1", "GF-B2", 845.0, 1.8, 5480.0),
            self._lot("C1", "GF-C3", 851.0, 1.4, 5560.0),
            self._lot("D1", "GF-D4", 690.0, 22.5, 3600.0),
        ]
        ledger = self.reducer.reduce_lots(lots)
        audit = self.gate.evaluate_ledger(ledger, submitted_policy_version=1)
        self.assertIn("GF-D4", audit.quarantined_reactors)
        self.assertEqual(audit.weight_map["GF-D4"], 0.0)
        self.assertEqual(audit.weight_map["GF-A1"], 1.0)

    def test_moderate_fouling_reactor_is_attenuated_not_quarantined(self) -> None:
        lots = [
            self._lot("A1", "GF-A1", 850.0, 1.5, 5500.0),
            self._lot("B1", "GF-B2", 848.0, 1.7, 5480.0),
            self._lot("C1", "GF-C3", 795.0, 8.2, 5100.0),
        ]
        ledger = self.reducer.reduce_lots(lots)
        audit = self.gate.evaluate_ledger(ledger, submitted_policy_version=1)
        self.assertIn("GF-C3", audit.attenuated_reactors)
        self.assertNotIn("GF-C3", audit.quarantined_reactors)
        self.assertGreater(audit.weight_map["GF-C3"], 0.0)
        self.assertLess(audit.weight_map["GF-C3"], 1.0)

    def test_stale_policy_version_rejected_with_typed_error(self) -> None:
        self.gate.advance_policy_version(4)
        ledger = self.reducer.reduce_lots([self._lot("A1", "GF-A1", 850.0, 1.4, 5500.0)])
        with self.assertRaises(StalePolicyVersionError) as ctx:
            self.gate.evaluate_ledger(ledger, submitted_policy_version=3)
        self.assertEqual(ctx.exception.expected_version, 4)
        self.assertEqual(ctx.exception.submitted_version, 3)

    def test_extreme_thermal_softmax_prevents_overflow_and_underflow_nan(self) -> None:
        huge = [10000.0, 10002.0, 9998.0]
        probs_hi = self.gate.stable_thermal_softmax(huge)
        self.assertTrue(all(math.isfinite(p) for p in probs_hi))
        self.assertAlmostEqual(sum(probs_hi), 1.0, places=12)

        tiny = [-10000.0, -10001.0, -50000.0]
        probs_lo = self.gate.stable_thermal_softmax(tiny)
        self.assertTrue(all(math.isfinite(p) for p in probs_lo))
        self.assertAlmostEqual(sum(probs_lo), 1.0, places=12)

    def test_stable_log_partition_handles_extreme_magnitudes(self) -> None:
        lp = self.gate.stable_log_partition([5000.0, 5000.0])
        self.assertAlmostEqual(lp, 5000.0 + math.log(2.0), places=9)
        self.assertEqual(self.gate.stable_log_partition([]), float("-inf"))

    def test_empty_ledger_produces_empty_audit_batch(self) -> None:
        empty_ledger = self.reducer.reduce_lots([])
        audit = self.gate.evaluate_ledger(empty_ledger, submitted_policy_version=1)
        self.assertEqual(audit.decisions, ())
        self.assertEqual(audit.weight_map, {})

    def test_policy_cannot_regress_to_older_version(self) -> None:
        self.gate.advance_policy_version(3)
        with self.assertRaises(StalePolicyVersionError):
            self.gate.update_policy(SlagGatePolicy(policy_version=2))


if __name__ == "__main__":
    unittest.main()
