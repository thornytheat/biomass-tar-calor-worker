from __future__ import annotations

import math
from statistics import median
from typing import Sequence

from biomass_tar_calor.reactor_shard_sum.contracts import QuantizedEnergyLedger
from biomass_tar_calor.slag_outlier_gate.contracts import (
    ReactorThermalMetrics,
    SlagAuditBatch,
    SlagGateDecision,
    SlagGatePolicy,
    StalePolicyVersionError,
)


class SlagOutlierGateService:
    """Detects gasifier slagging/bridging reactors and applies overflow-safe attenuation."""

    def __init__(self, policy: SlagGatePolicy | None = None) -> None:
        self._policy = policy or SlagGatePolicy()

    @property
    def active_policy_version(self) -> int:
        return self._policy.policy_version

    @property
    def policy(self) -> SlagGatePolicy:
        """Immutable snapshot of the active policy for lock-free per-commit evaluation."""
        return self._policy

    def update_policy(self, new_policy: SlagGatePolicy) -> None:
        if new_policy.policy_version < self._policy.policy_version:
            raise StalePolicyVersionError(self._policy.policy_version, new_policy.policy_version)
        self._policy = new_policy

    def advance_policy_version(self, new_version: int) -> None:
        if new_version < self._policy.policy_version:
            raise StalePolicyVersionError(self._policy.policy_version, new_version)
        self._policy = SlagGatePolicy(
            policy_version=new_version,
            tar_warn_g_nm3=self._policy.tar_warn_g_nm3,
            tar_quarantine_g_nm3=self._policy.tar_quarantine_g_nm3,
            temp_drop_warn_c=self._policy.temp_drop_warn_c,
            temp_drop_quarantine_c=self._policy.temp_drop_quarantine_c,
            lhv_deviation_z_warn=self._policy.lhv_deviation_z_warn,
            lhv_deviation_z_quarantine=self._policy.lhv_deviation_z_quarantine,
            attenuation_slope=self._policy.attenuation_slope,
            min_attenuated_weight=self._policy.min_attenuated_weight,
        )

    def stable_thermal_softmax(self, thermal_scores: Sequence[float]) -> tuple[float, ...]:
        if not thermal_scores:
            return ()
        cleaned = [s if math.isfinite(s) else -1e9 for s in thermal_scores]
        hi = max(cleaned)
        shifted_terms: list[float] = []
        for s in cleaned:
            gap = s - hi
            if gap < -700.0:
                shifted_terms.append(0.0)
            else:
                shifted_terms.append(math.exp(gap))
        total = math.fsum(shifted_terms)
        if total <= 0.0 or not math.isfinite(total):
            uniform = 1.0 / len(cleaned)
            return tuple(uniform for _ in cleaned)
        return tuple(term / total for term in shifted_terms)

    def stable_log_partition(self, thermal_scores: Sequence[float]) -> float:
        if not thermal_scores:
            return float("-inf")
        cleaned = [s if math.isfinite(s) else -1e9 for s in thermal_scores]
        hi = max(cleaned)
        terms = [math.exp(s - hi) for s in cleaned if (s - hi) >= -700.0]
        total = math.fsum(terms)
        if total <= 0.0:
            return hi
        return hi + math.log(total)

    def _robust_scale(self, values: Sequence[float]) -> tuple[float, float]:
        if not values:
            return 0.0, 1.0
        med = float(median(values))
        abs_devs = [abs(v - med) for v in values]
        mad = float(median(abs_devs))
        physical_floor = max(abs(med) * 0.03, 1.0)
        scale = max(1.4826 * mad, physical_floor)
        return med, scale

    def extract_metrics(self, ledger: QuantizedEnergyLedger) -> tuple[ReactorThermalMetrics, ...]:
        subtotals = ledger.reactor_subtotals
        if not subtotals:
            return ()
        lhv_vals = [float(sub.weighted_lhv_kj_nm3) for sub in subtotals]
        temp_vals = [float(sub.mean_bed_temp_c) for sub in subtotals]
        med_lhv, scale_lhv = self._robust_scale(lhv_vals)
        med_temp = float(median(temp_vals))

        metrics: list[ReactorThermalMetrics] = []
        for sub in subtotals:
            mean_tar = float(sub.mean_tar_g_nm3)
            mean_temp = float(sub.mean_bed_temp_c)
            lhv = float(sub.weighted_lhv_kj_nm3)
            temp_drop = max(0.0, med_temp - mean_temp)
            lhv_z = abs(lhv - med_lhv) / scale_lhv
            tar_excess = max(0.0, mean_tar - self._policy.tar_warn_g_nm3)
            raw_score = (
                0.45 * tar_excess
                + 0.04 * max(0.0, temp_drop - self._policy.temp_drop_warn_c)
                + 0.80 * max(0.0, lhv_z - self._policy.lhv_deviation_z_warn)
            )
            metrics.append(
                ReactorThermalMetrics(
                    reactor_id=sub.reactor_id,
                    active_lots=sub.active_lot_count,
                    mean_tar_g_nm3=mean_tar,
                    mean_bed_temp_c=mean_temp,
                    weighted_lhv_kj_nm3=lhv,
                    raw_thermal_score=raw_score,
                )
            )
        return tuple(metrics)

    def evaluate_ledger(
        self,
        ledger: QuantizedEnergyLedger,
        submitted_policy_version: int,
    ) -> SlagAuditBatch:
        if submitted_policy_version != self._policy.policy_version:
            raise StalePolicyVersionError(self._policy.policy_version, submitted_policy_version)

        metrics = self.extract_metrics(ledger)
        if not metrics:
            return SlagAuditBatch(
                policy_version=self._policy.policy_version,
                decisions=(),
                quarantined_reactors=(),
                attenuated_reactors=(),
                weight_map={},
            )

        med_temp = float(median([m.mean_bed_temp_c for m in metrics]))
        med_lhv, scale_lhv = self._robust_scale([m.weighted_lhv_kj_nm3 for m in metrics])
        probs = self.stable_thermal_softmax([m.raw_thermal_score for m in metrics])

        decisions: list[SlagGateDecision] = []
        quarantined: list[str] = []
        attenuated: list[str] = []
        weights: dict[str, float] = {}

        for item, risk_prob in zip(metrics, probs):
            temp_drop = max(0.0, med_temp - item.mean_bed_temp_c)
            lhv_z = abs(item.weighted_lhv_kj_nm3 - med_lhv) / scale_lhv

            is_quarantined = (
                item.mean_tar_g_nm3 >= self._policy.tar_quarantine_g_nm3
                or temp_drop >= self._policy.temp_drop_quarantine_c
                or (lhv_z >= self._policy.lhv_deviation_z_quarantine and item.mean_tar_g_nm3 >= self._policy.tar_warn_g_nm3)
            )
            is_warn = (
                item.mean_tar_g_nm3 >= self._policy.tar_warn_g_nm3
                or temp_drop >= self._policy.temp_drop_warn_c
                or lhv_z >= self._policy.lhv_deviation_z_warn
            )

            if is_quarantined:
                weight = 0.0
                reason = f"quarantined_slagging(tar={item.mean_tar_g_nm3:.2f},temp_drop={temp_drop:.1f})"
                quarantined.append(item.reactor_id)
            elif is_warn:
                decay = math.exp(-self._policy.attenuation_slope * min(item.raw_thermal_score, 50.0))
                weight = max(self._policy.min_attenuated_weight, min(0.95, decay))
                reason = f"attenuated_fouling(tar={item.mean_tar_g_nm3:.2f},temp_drop={temp_drop:.1f})"
                attenuated.append(item.reactor_id)
            else:
                weight = 1.0
                reason = "nominal"

            weights[item.reactor_id] = weight
            decisions.append(
                SlagGateDecision(
                    reactor_id=item.reactor_id,
                    policy_version=self._policy.policy_version,
                    severity_score=item.raw_thermal_score,
                    normalized_risk_prob=risk_prob,
                    attenuation_weight=weight,
                    quarantined=is_quarantined,
                    reason=reason,
                )
            )

        return SlagAuditBatch(
            policy_version=self._policy.policy_version,
            decisions=tuple(decisions),
            quarantined_reactors=tuple(sorted(quarantined)),
            attenuated_reactors=tuple(sorted(attenuated)),
            weight_map=weights,
        )
