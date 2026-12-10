from __future__ import annotations

import math
import unittest

from biomass_tar_calor.syngas_lot_reader.contracts import SyngasLotRecord
from biomass_tar_calor.tar_caloric_align import TarCaloricAlignService


class TestTarCaloricAlign(unittest.TestCase):
    def setUp(self) -> None:
        self.aligner = TarCaloricAlignService()

    def _lot(
        self,
        lot_id: str,
        co: float,
        h2: float,
        ch4: float,
        temp: float,
        tar: float = 1.5,
        purge: bool = False,
        padding: bool = False,
    ) -> SyngasLotRecord:
        return SyngasLotRecord(
            lot_id=lot_id,
            reactor_id="GF-A1",
            observed_ts=1733703000,
            co_frac=co,
            h2_frac=h2,
            ch4_frac=ch4,
            bed_temp_c=temp,
            tar_load_g_nm3=tar,
            lhv_kj_nm3=5500.0,
            flow_nm3_h=150.0,
            is_purge_n2=purge,
            is_padding=padding,
        )

    def test_large_offset_standardization_avoids_catastrophic_cancellation(self) -> None:
        offset = 1e9
        lots = [
            self._lot("L1", offset + 1.0, offset + 2.0, offset + 0.5, offset + 10.0),
            self._lot("L2", offset + 2.0, offset + 4.0, offset + 1.5, offset + 20.0),
            self._lot("L3", offset + 3.0, offset + 6.0, offset + 2.5, offset + 30.0),
        ]
        pack = self.aligner.align_lots(lots)
        self.assertAlmostEqual(pack.stats.means[0], offset + 2.0, places=6)
        self.assertAlmostEqual(pack.stats.stds[0], math.sqrt(2.0 / 3.0), places=9)
        self.assertAlmostEqual(pack.stats.stds[3], math.sqrt(200.0 / 3.0), places=9)
        z0 = [row.standardized_features[0] for row in pack.rows]
        self.assertAlmostEqual(z0[0], -math.sqrt(1.5), places=9)
        self.assertAlmostEqual(z0[1], 0.0, places=9)
        self.assertAlmostEqual(z0[2], math.sqrt(1.5), places=9)

    def test_zero_variance_channels_yield_finite_zero_without_nan(self) -> None:
        lots = [
            self._lot("C1", 21.0, 16.0, 3.5, 850.0),
            self._lot("C2", 21.0, 16.0, 3.5, 850.0),
            self._lot("C3", 21.0, 16.0, 3.5, 850.0),
        ]
        pack = self.aligner.align_lots(lots)
        self.assertEqual(len(pack.stats.zero_variance_channels), 4)
        for row in pack.rows:
            self.assertEqual(row.standardized_features, (0.0, 0.0, 0.0, 0.0))

    def test_empty_or_all_masked_reactor_returns_safe_empty_pack(self) -> None:
        masked_lots = [
            self._lot("MSK1", 0.0, 0.0, 0.0, 800.0, purge=True),
            self._lot("MSK2", 99.0, 99.0, 99.0, 999.0, padding=True),
        ]
        pack = self.aligner.align_lots(masked_lots)
        self.assertTrue(pack.is_empty_reactor)
        self.assertEqual(pack.rows, ())
        self.assertEqual(pack.stats.count, 0)
        self.assertEqual(pack.confidence_sum, 0.0)

    def test_extreme_tar_surge_confidence_scaling_no_overflow_or_underflow_nan(self) -> None:
        scores = [-50000.0, -49999.0, -100000.0]
        probs = self.aligner.normalize_tar_confidences(scores)
        self.assertEqual(len(probs), 3)
        self.assertTrue(all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)

        high_scores = [25000.0, 25001.0, 24999.0]
        high_probs = self.aligner.normalize_tar_confidences(high_scores)
        self.assertTrue(all(math.isfinite(p) for p in high_probs))
        self.assertAlmostEqual(sum(high_probs), 1.0, places=12)

    def test_merge_anchor_stats_matches_full_batch_regardless_of_split(self) -> None:
        lots = [
            self._lot(f"S{i}", 1e8 + i * 0.25, 16.0 + i * 0.4, 3.1 + i * 0.15, 830.0 + i * 3.5)
            for i in range(9)
        ]
        full_stats = self.aligner.compute_anchor_stats(lots)

        s_a = self.aligner.compute_anchor_stats(lots[:2])
        s_b = self.aligner.compute_anchor_stats(lots[2:6])
        s_c = self.aligner.compute_anchor_stats(lots[6:])
        merged_1 = self.aligner.merge_anchor_stats(self.aligner.merge_anchor_stats(s_a, s_b), s_c)
        merged_2 = self.aligner.merge_anchor_stats(s_c, self.aligner.merge_anchor_stats(s_b, s_a))

        self.assertEqual(full_stats.means, merged_1.means)
        self.assertEqual(full_stats.stds, merged_1.stds)
        self.assertEqual(merged_1.means, merged_2.means)
        self.assertEqual(merged_1.stds, merged_2.stds)

    def test_tar_surge_assigns_lower_confidence_to_high_tar_lot(self) -> None:
        lots = [
            self._lot("CLEAN", 22.0, 17.0, 3.6, 850.0, tar=1.0),
            self._lot("FOULED", 21.0, 16.0, 3.2, 780.0, tar=18.0),
        ]
        pack = self.aligner.align_lots(lots)
        by_id = {row.lot_id: row for row in pack.rows}
        self.assertGreater(by_id["CLEAN"].tar_confidence, by_id["FOULED"].tar_confidence)

    def test_merge_with_empty_stats_identity(self) -> None:
        lots = [
            self._lot("E1", 20.0, 15.0, 3.0, 840.0),
            self._lot("E2", 22.0, 17.0, 3.4, 860.0),
        ]
        empty_stats = self.aligner.compute_anchor_stats([])
        non_empty = self.aligner.compute_anchor_stats(lots)
        self.assertEqual(self.aligner.merge_anchor_stats(empty_stats, non_empty).means, non_empty.means)
        self.assertEqual(self.aligner.merge_anchor_stats(non_empty, empty_stats).stds, non_empty.stds)


if __name__ == "__main__":
    unittest.main()
