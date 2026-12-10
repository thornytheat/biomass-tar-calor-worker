from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from biomass_tar_calor.syngas_lot_reader.contracts import SyngasLotRecord
from biomass_tar_calor.tar_caloric_align.contracts import (
    AlignedFeatureRow,
    CaloricAnchorStats,
    FEATURE_NAMES,
    ReactorAlignmentPack,
    TarConfidenceConfig,
)

ALIGN_PRECISION = 34
ZERO_DEC = Decimal("0")


class TarCaloricAlignService:
    """Computes shift-invariant centered standardization and stable tar-surge confidences."""

    def __init__(self, config: TarConfidenceConfig | None = None) -> None:
        self._config = config or TarConfidenceConfig()

    def _to_dec(self, value: float) -> Decimal:
        return Decimal(repr(float(value)))

    def compute_anchor_stats(self, lots: Sequence[SyngasLotRecord]) -> CaloricAnchorStats:
        active = [
            lot
            for lot in lots
            if not lot.is_padding and not lot.is_purge_n2 and lot.flow_nm3_h > 0.0
        ]
        if not active:
            zeros_dec = (ZERO_DEC, ZERO_DEC, ZERO_DEC, ZERO_DEC)
            zeros_f = (0.0, 0.0, 0.0, 0.0)
            return CaloricAnchorStats(
                count=0,
                anchors=zeros_dec,
                sum_delta=zeros_dec,
                sum_sq_delta=zeros_dec,
                means=zeros_f,
                stds=zeros_f,
                zero_variance_channels=FEATURE_NAMES,
            )

        ordered = sorted(active, key=lambda rec: rec.canonical_key())
        n = len(ordered)
        n_dec = Decimal(n)

        with localcontext() as ctx:
            ctx.prec = ALIGN_PRECISION
            first_vec = ordered[0].feature_tuple()
            anchors = tuple(self._to_dec(v) for v in first_vec)
            sum_d = [ZERO_DEC, ZERO_DEC, ZERO_DEC, ZERO_DEC]
            sum_d2 = [ZERO_DEC, ZERO_DEC, ZERO_DEC, ZERO_DEC]

            for lot in ordered:
                vec = lot.feature_tuple()
                for ch in range(4):
                    delta = self._to_dec(vec[ch]) - anchors[ch]
                    sum_d[ch] += delta
                    sum_d2[ch] += delta * delta

            means_list: list[float] = []
            stds_list: list[float] = []
            zero_var: list[str] = []
            floor_dec = self._to_dec(self._config.variance_floor)

            for ch in range(4):
                mean_delta = sum_d[ch] / n_dec
                mean_val = anchors[ch] + mean_delta
                centered_sq = sum_d2[ch] - (sum_d[ch] * sum_d[ch]) / n_dec
                if centered_sq < ZERO_DEC:
                    centered_sq = ZERO_DEC
                variance = centered_sq / n_dec
                means_list.append(float(mean_val))
                if variance <= floor_dec:
                    stds_list.append(0.0)
                    zero_var.append(FEATURE_NAMES[ch])
                else:
                    stds_list.append(float(variance.sqrt()))

        return CaloricAnchorStats(
            count=n,
            anchors=(anchors[0], anchors[1], anchors[2], anchors[3]),
            sum_delta=(sum_d[0], sum_d[1], sum_d[2], sum_d[3]),
            sum_sq_delta=(sum_d2[0], sum_d2[1], sum_d2[2], sum_d2[3]),
            means=(means_list[0], means_list[1], means_list[2], means_list[3]),
            stds=(stds_list[0], stds_list[1], stds_list[2], stds_list[3]),
            zero_variance_channels=tuple(zero_var),
        )

    def merge_anchor_stats(self, left: CaloricAnchorStats, right: CaloricAnchorStats) -> CaloricAnchorStats:
        if left.count == 0:
            return right
        if right.count == 0:
            return left

        total_n = left.count + right.count
        n_left = Decimal(left.count)
        n_right = Decimal(right.count)
        n_total = Decimal(total_n)

        with localcontext() as ctx:
            ctx.prec = ALIGN_PRECISION
            merged_anchors: list[Decimal] = []
            merged_sum_d: list[Decimal] = []
            merged_sum_d2: list[Decimal] = []
            means_list: list[float] = []
            stds_list: list[float] = []
            zero_var: list[str] = []
            floor_dec = self._to_dec(self._config.variance_floor)

            for ch in range(4):
                new_anchor = min(left.anchors[ch], right.anchors[ch])
                shift_l = left.anchors[ch] - new_anchor
                shift_r = right.anchors[ch] - new_anchor

                l_d = left.sum_delta[ch] + n_left * shift_l
                l_d2 = (
                    left.sum_sq_delta[ch]
                    + Decimal(2) * shift_l * left.sum_delta[ch]
                    + n_left * shift_l * shift_l
                )
                r_d = right.sum_delta[ch] + n_right * shift_r
                r_d2 = (
                    right.sum_sq_delta[ch]
                    + Decimal(2) * shift_r * right.sum_delta[ch]
                    + n_right * shift_r * shift_r
                )

                tot_d = l_d + r_d
                tot_d2 = l_d2 + r_d2
                merged_anchors.append(new_anchor)
                merged_sum_d.append(tot_d)
                merged_sum_d2.append(tot_d2)

                mean_val = new_anchor + tot_d / n_total
                centered_sq = tot_d2 - (tot_d * tot_d) / n_total
                if centered_sq < ZERO_DEC:
                    centered_sq = ZERO_DEC
                variance = centered_sq / n_total
                means_list.append(float(mean_val))
                if variance <= floor_dec:
                    stds_list.append(0.0)
                    zero_var.append(FEATURE_NAMES[ch])
                else:
                    stds_list.append(float(variance.sqrt()))

        return CaloricAnchorStats(
            count=total_n,
            anchors=(merged_anchors[0], merged_anchors[1], merged_anchors[2], merged_anchors[3]),
            sum_delta=(merged_sum_d[0], merged_sum_d[1], merged_sum_d[2], merged_sum_d[3]),
            sum_sq_delta=(merged_sum_d2[0], merged_sum_d2[1], merged_sum_d2[2], merged_sum_d2[3]),
            means=(means_list[0], means_list[1], means_list[2], means_list[3]),
            stds=(stds_list[0], stds_list[1], stds_list[2], stds_list[3]),
            zero_variance_channels=tuple(zero_var),
        )

    def normalize_tar_confidences(self, raw_scores: Sequence[float]) -> tuple[float, ...]:
        if not raw_scores:
            return ()
        finite_scores = [s if math.isfinite(s) else -1e6 for s in raw_scores]
        peak = max(finite_scores)
        shifted_exps: list[float] = []
        for score in finite_scores:
            diff = score - peak
            if diff < -700.0:
                shifted_exps.append(0.0)
            else:
                shifted_exps.append(math.exp(diff))
        denom = math.fsum(shifted_exps)
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(finite_scores)
            return tuple(uniform for _ in finite_scores)
        return tuple(val / denom for val in shifted_exps)

    def score_tar_surge(self, lot: SyngasLotRecord) -> float:
        cfg = self._config
        temp_gap = abs(lot.bed_temp_c - cfg.temp_reference_c)
        return -(cfg.tar_penalty_slope * lot.tar_load_g_nm3 + cfg.temp_drift_scale * temp_gap)

    def align_lots(
        self,
        lots: Sequence[SyngasLotRecord],
        stats: CaloricAnchorStats | None = None,
    ) -> ReactorAlignmentPack:
        active = sorted(
            (lot for lot in lots if not lot.is_padding and not lot.is_purge_n2 and lot.flow_nm3_h > 0.0),
            key=lambda rec: rec.canonical_key(),
        )
        anchor_stats = stats if stats is not None else self.compute_anchor_stats(active)
        if not active or anchor_stats.count == 0:
            return ReactorAlignmentPack(
                stats=anchor_stats,
                rows=(),
                is_empty_reactor=True,
                confidence_sum=0.0,
            )

        raw_scores = [self.score_tar_surge(lot) for lot in active]
        confidences = self.normalize_tar_confidences(raw_scores)

        aligned_rows: list[AlignedFeatureRow] = []
        with localcontext() as ctx:
            ctx.prec = ALIGN_PRECISION
            n_dec = Decimal(anchor_stats.count)
            exact_means = [
                anchor_stats.anchors[ch] + anchor_stats.sum_delta[ch] / n_dec
                for ch in range(4)
            ]
            exact_stds = [self._to_dec(anchor_stats.stds[ch]) for ch in range(4)]

            for lot, conf in zip(active, confidences):
                vec = lot.feature_tuple()
                z_vals: list[float] = []
                for ch in range(4):
                    if anchor_stats.stds[ch] <= 0.0:
                        z_vals.append(0.0)
                    else:
                        z_dec = (self._to_dec(vec[ch]) - exact_means[ch]) / exact_stds[ch]
                        z_f = float(z_dec)
                        z_vals.append(z_f if math.isfinite(z_f) else 0.0)
                aligned_rows.append(
                    AlignedFeatureRow(
                        lot_id=lot.lot_id,
                        reactor_id=lot.reactor_id,
                        observed_ts=lot.observed_ts,
                        standardized_features=(z_vals[0], z_vals[1], z_vals[2], z_vals[3]),
                        tar_confidence=max(conf, self._config.min_confidence) if conf > 0.0 else 0.0,
                        lhv_kj_nm3=lot.lhv_kj_nm3,
                        flow_nm3_h=lot.flow_nm3_h,
                    )
                )

        conf_sum = math.fsum(row.tar_confidence for row in aligned_rows)
        return ReactorAlignmentPack(
            stats=anchor_stats,
            rows=tuple(aligned_rows),
            is_empty_reactor=False,
            confidence_sum=conf_sum,
        )
