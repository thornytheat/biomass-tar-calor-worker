from __future__ import annotations

from decimal import Decimal
import random
import unittest

from biomass_tar_calor.reactor_shard_sum import ReactorShardSumService
from biomass_tar_calor.syngas_lot_reader.contracts import SyngasLotRecord


class TestReactorShardSum(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = ReactorShardSumService()

    def _lot(
        self,
        lot_id: str,
        reactor_id: str,
        lhv: float,
        flow: float,
        ts: int = 1733703000,
        purge: bool = False,
        padding: bool = False,
    ) -> SyngasLotRecord:
        return SyngasLotRecord(
            lot_id=lot_id,
            reactor_id=reactor_id,
            observed_ts=ts,
            co_frac=21.5,
            h2_frac=16.8,
            ch4_frac=3.5,
            bed_temp_c=848.0,
            tar_load_g_nm3=1.6,
            lhv_kj_nm3=lhv,
            flow_nm3_h=flow,
            is_purge_n2=purge,
            is_padding=padding,
        )

    def test_exact_invariance_across_single_micro_full_and_shuffled(self) -> None:
        lots = [
            self._lot(f"L{i:02d}", f"GF-{chr(65 + (i % 3))}{i % 3 + 1}", 5100.123456 + i * 47.333333, 120.111111 + i * 3.777777, ts=1000 + i * 10)
            for i in range(15)
        ]
        full = self.reducer.reduce_lots(lots)

        single_shards = [self.reducer.build_contributions([lot]) for lot in lots]
        from_single = self.reducer.merge_contribution_shards(single_shards)

        micro_shards = [self.reducer.build_contributions(lots[i : i + 4]) for i in range(0, len(lots), 4)]
        from_micro = self.reducer.merge_contribution_shards(micro_shards)

        shuffled = list(lots)
        random.Random(9810).shuffle(shuffled)
        from_shuffled = self.reducer.reduce_lots(shuffled)

        self.assertEqual(full.total_energy_kj, from_single.total_energy_kj)
        self.assertEqual(full.total_energy_kj, from_micro.total_energy_kj)
        self.assertEqual(full.total_energy_kj, from_shuffled.total_energy_kj)
        self.assertEqual(full.weighted_lhv_kj_nm3, from_single.weighted_lhv_kj_nm3)
        self.assertEqual(full.weighted_lhv_kj_nm3, from_micro.weighted_lhv_kj_nm3)
        self.assertEqual(full.weighted_lhv_kj_nm3, from_shuffled.weighted_lhv_kj_nm3)

    def test_purge_and_padding_lots_contribute_strictly_zero(self) -> None:
        clean = [
            self._lot("A1", "GF-A1", 5500.0, 150.0, ts=1000),
            self._lot("B1", "GF-B2", 5800.0, 140.0, ts=1010),
        ]
        padded = clean + [
            self._lot("P1", "GF-A1", 9999.0, 500.0, ts=1020, purge=True),
            self._lot("P2", "GF-B2", 9999.0, 500.0, ts=1030, padding=True),
        ]
        r_clean = self.reducer.reduce_lots(clean)
        r_padded = self.reducer.reduce_lots(padded)
        self.assertEqual(r_clean.total_energy_kj, r_padded.total_energy_kj)
        self.assertEqual(r_clean.total_flow_nm3, r_padded.total_flow_nm3)
        self.assertEqual(r_clean.active_lot_count, r_padded.active_lot_count)

    def test_late_reactor_retraction_matches_clean_exclusion_exactly(self) -> None:
        lots = [
            self._lot("A1", "GF-A1", 5420.5, 148.2, ts=1000),
            self._lot("B1", "GF-B2", 5610.75, 162.4, ts=1010),
            self._lot("C1", "GF-C3", 5290.125, 134.8, ts=1020),
            self._lot("C2", "GF-C3", 5310.875, 141.6, ts=1030),
        ]
        all_contribs = self.reducer.build_contributions(lots)
        receipt = self.reducer.retract_contributions(all_contribs, ["GF-C3"])
        fresh = self.reducer.reduce_lots([lot for lot in lots if lot.reactor_id != "GF-C3"])

        self.assertEqual(receipt.remaining_ledger.total_energy_kj, fresh.total_energy_kj)
        self.assertEqual(receipt.remaining_ledger.total_flow_nm3, fresh.total_flow_nm3)
        self.assertEqual(receipt.remaining_ledger.weighted_lhv_kj_nm3, fresh.weighted_lhv_kj_nm3)
        self.assertEqual(len(receipt.retracted_lot_keys), 2)

    def test_reactor_weight_attenuation_and_quarantine_zero(self) -> None:
        lots = [
            self._lot("A1", "GF-A1", 5600.0, 100.0, ts=1000),
            self._lot("D1", "GF-D4", 3500.0, 100.0, ts=1010),
        ]
        ledger = self.reducer.reduce_lots(lots, reactor_weights={"GF-A1": 1.0, "GF-D4": 0.0})
        self.assertEqual(ledger.active_lot_count, 1)
        self.assertEqual(ledger.weighted_lhv_kj_nm3, Decimal("5600.000000000"))

    def test_balanced_tree_sum_handles_huge_and_tiny_magnitudes(self) -> None:
        vals = [Decimal("1e16"), Decimal("0.000000001"), Decimal("-1e16"), Decimal("0.000000002")]
        result = self.reducer.balanced_tree_sum(vals)
        self.assertEqual(result, Decimal("0.000000003"))

    def test_empty_contributions_returns_zero_ledger(self) -> None:
        ledger = self.reducer.reduce_contributions([])
        self.assertEqual(ledger.active_lot_count, 0)
        self.assertEqual(ledger.total_energy_kj, Decimal("0.000000000"))
        self.assertEqual(ledger.weighted_lhv_kj_nm3, Decimal("0.000000000"))

    def test_merge_shards_deduplicates_repeated_lot_key(self) -> None:
        lot = self._lot("DUP1", "GF-A1", 5500.0, 120.0, ts=1000)
        c1 = self.reducer.build_contributions([lot])
        c2 = self.reducer.build_contributions([lot])
        merged = self.reducer.merge_contribution_shards([c1, c2])
        self.assertEqual(merged.active_lot_count, 1)
        self.assertEqual(merged.total_energy_kj, Decimal("660000.000000000"))


if __name__ == "__main__":
    unittest.main()
