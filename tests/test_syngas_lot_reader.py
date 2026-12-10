from __future__ import annotations

from pathlib import Path
import unittest

from biomass_tar_calor.syngas_lot_reader import (
    SyngasLotReaderService,
    SyngasLotRecord,
    WindowPolicy,
)


class TestSyngasLotReader(unittest.TestCase):
    def setUp(self) -> None:
        self.reader = SyngasLotReaderService()
        self.policy = WindowPolicy(window_start_ts=1000, window_cutoff_ts=2000)

    def _lot(
        self,
        lot_id: str,
        reactor_id: str = "GF-A1",
        ts: int = 1500,
        flow: float = 150.0,
        purge: bool = False,
        padding: bool = False,
        co: float = 21.5,
    ) -> SyngasLotRecord:
        return SyngasLotRecord(
            lot_id=lot_id,
            reactor_id=reactor_id,
            observed_ts=ts,
            co_frac=co,
            h2_frac=16.5,
            ch4_frac=3.4,
            bed_temp_c=845.0,
            tar_load_g_nm3=1.6,
            lhv_kj_nm3=5450.0,
            flow_nm3_h=flow,
            is_purge_n2=purge,
            is_padding=padding,
        )

    def test_causal_window_rejects_future_and_pre_window_lots(self) -> None:
        lots = [
            self._lot("L-PRE", ts=999),
            self._lot("L-IN-1", ts=1000),
            self._lot("L-IN-2", ts=2000),
            self._lot("L-FUT", ts=2001),
        ]
        report = self.reader.filter_and_order(lots, self.policy)
        self.assertEqual([x.lot_id for x in report.active_lots], ["L-IN-1", "L-IN-2"])
        self.assertEqual(report.future_cutoff_ids, ("L-FUT",))
        self.assertEqual(report.pre_window_ids, ("L-PRE",))

    def test_purge_nitrogen_and_padding_frames_excluded(self) -> None:
        lots = [
            self._lot("L-OK", ts=1200),
            self._lot("L-N2", ts=1250, purge=True),
            self._lot("L-PAD", ts=1300, padding=True),
            self._lot("L-ZERO-FLOW", ts=1350, flow=0.0),
        ]
        report = self.reader.filter_and_order(lots, self.policy)
        self.assertEqual([x.lot_id for x in report.active_lots], ["L-OK"])
        self.assertEqual(report.purge_excluded_ids, ("L-N2",))
        self.assertEqual(report.padding_excluded_ids, ("L-PAD",))
        self.assertEqual(report.invalid_telemetry_ids, ("L-ZERO-FLOW",))

    def test_non_finite_telemetry_rejected(self) -> None:
        lots = [
            self._lot("L-GOOD", ts=1200),
            self._lot("L-NAN", ts=1210, co=float("nan")),
            self._lot("L-INF", ts=1220, co=float("inf")),
        ]
        report = self.reader.filter_and_order(lots, self.policy)
        self.assertEqual([x.lot_id for x in report.active_lots], ["L-GOOD"])
        self.assertEqual(set(report.invalid_telemetry_ids), {"L-NAN", "L-INF"})

    def test_canonical_ordering_independent_of_input_order(self) -> None:
        lots = [
            self._lot("L-3", reactor_id="GF-C3", ts=1400),
            self._lot("L-1", reactor_id="GF-A1", ts=1600),
            self._lot("L-2", reactor_id="GF-A1", ts=1200),
        ]
        rep_a = self.reader.filter_and_order(lots, self.policy)
        rep_b = self.reader.filter_and_order(list(reversed(lots)), self.policy)
        self.assertEqual(rep_a.active_lots, rep_b.active_lots)
        self.assertEqual([x.lot_id for x in rep_a.active_lots], ["L-2", "L-1", "L-3"])

    def test_micro_batch_slicing_and_reactor_partitioning(self) -> None:
        lots = [
            self._lot("A1", reactor_id="GF-A1", ts=1100),
            self._lot("A2", reactor_id="GF-A1", ts=1200),
            self._lot("B1", reactor_id="GF-B2", ts=1300),
            self._lot("C1", reactor_id="GF-C3", ts=1400),
            self._lot("P1", reactor_id="GF-C3", ts=1450, padding=True),
        ]
        slices = self.reader.slice_micro_batches(lots, self.policy, micro_batch_size=2)
        self.assertEqual(len(slices), 2)
        self.assertEqual(sum(len(s.active_lots) for s in slices), 4)
        self.assertEqual(slices[0].masked_count, 1)

        shards = self.reader.partition_by_reactor(lots, self.policy, reverse_reactors=True)
        self.assertEqual([s.reactor_ids[0] for s in shards], ["GF-C3", "GF-B2", "GF-A1"])

    def test_duplicate_lot_keys_deduplicated_deterministically(self) -> None:
        lots = [
            self._lot("DUP-1", reactor_id="GF-A1", ts=1200),
            self._lot("DUP-1", reactor_id="GF-A1", ts=1200),
            self._lot("UNIQ-2", reactor_id="GF-A1", ts=1300),
        ]
        report = self.reader.filter_and_order(lots, self.policy)
        self.assertEqual(len(report.active_lots), 2)
        self.assertEqual(report.duplicate_dropped_ids, ("DUP-1",))

    def test_load_sample_run_file_and_canonical_digest_invariant(self) -> None:
        sample = Path(__file__).resolve().parents[1] / "sample_data" / "straw_pellet_run.json"
        policy, lots, meta = self.reader.load_run_file(sample)
        self.assertEqual(meta["run_id"], "straw-pellet-shift-09")
        rep = self.reader.filter_and_order(lots, policy)
        self.assertEqual(len(rep.future_cutoff_ids), 1)
        self.assertEqual(len(rep.purge_excluded_ids), 1)
        d1 = self.reader.compute_canonical_digest(rep.active_lots)
        d2 = self.reader.compute_canonical_digest(list(reversed(rep.active_lots)))
        self.assertEqual(d1, d2)


if __name__ == "__main__":
    unittest.main()
