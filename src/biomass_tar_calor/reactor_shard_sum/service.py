from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Iterable, Mapping, Sequence

from biomass_tar_calor.reactor_shard_sum.contracts import (
    QuantizedEnergyLedger,
    ReactorContribution,
    ReactorEnergySubtotal,
    RetractionReceipt,
    ShardReductionConfig,
)
from biomass_tar_calor.syngas_lot_reader.contracts import SyngasLotRecord

ZERO_DEC = Decimal("0")


class ReactorShardSumService:
    """Exact 28-digit Decimal balanced binary-tree kilojoule reducer across gasifier shards."""

    def __init__(self, config: ShardReductionConfig | None = None) -> None:
        self._config = config or ShardReductionConfig()
        self._energy_q = Decimal(self._config.energy_quantum)
        self._flow_q = Decimal(self._config.flow_quantum)

    def _quantize_energy(self, value: Decimal) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            return value.quantize(self._energy_q, rounding=ROUND_HALF_EVEN)

    def _quantize_flow(self, value: Decimal) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            return value.quantize(self._flow_q, rounding=ROUND_HALF_EVEN)

    def _dec(self, raw: float) -> Decimal:
        return Decimal(repr(float(raw)))

    def lot_to_contribution(
        self,
        lot: SyngasLotRecord,
        reactor_weight: float = 1.0,
    ) -> ReactorContribution | None:
        if lot.is_padding or lot.is_purge_n2 or lot.flow_nm3_h <= 0.0:
            return None
        if reactor_weight <= 0.0:
            return None
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            w_dec = self._dec(reactor_weight)
            flow_dec = self._quantize_flow(self._dec(lot.flow_nm3_h) * w_dec)
            if flow_dec <= ZERO_DEC:
                return None
            lhv_dec = self._dec(lot.lhv_kj_nm3)
            tar_dec = self._dec(lot.tar_load_g_nm3)
            temp_dec = self._dec(lot.bed_temp_c)
            energy_dec = self._quantize_energy(lhv_dec * flow_dec)
            tar_mass = self._quantize_energy(tar_dec * flow_dec)
            temp_w = self._quantize_energy(temp_dec * flow_dec)
        return ReactorContribution(
            reactor_id=lot.reactor_id,
            lot_id=lot.lot_id,
            observed_ts=lot.observed_ts,
            energy_kj=energy_dec,
            flow_nm3=flow_dec,
            tar_mass_g=tar_mass,
            bed_temp_weighted=temp_w,
        )

    def balanced_tree_sum(self, values: Sequence[Decimal]) -> Decimal:
        if not values:
            return ZERO_DEC
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            layer = list(values)
            while len(layer) > 1:
                next_layer: list[Decimal] = []
                idx = 0
                limit = len(layer)
                while idx < limit:
                    if idx + 1 < limit:
                        next_layer.append(layer[idx] + layer[idx + 1])
                    else:
                        next_layer.append(layer[idx])
                    idx += 2
                layer = next_layer
            return layer[0]

    def build_contributions(
        self,
        lots: Iterable[SyngasLotRecord],
        reactor_weights: Mapping[str, float] | None = None,
    ) -> tuple[ReactorContribution, ...]:
        contribs: list[ReactorContribution] = []
        seen: set[tuple[str, str]] = set()
        ordered_lots = sorted(lots, key=lambda rec: rec.canonical_key())
        for lot in ordered_lots:
            lot_key = (lot.reactor_id, lot.lot_id)
            if lot_key in seen:
                continue
            weight = 1.0 if reactor_weights is None else float(reactor_weights.get(lot.reactor_id, 1.0))
            contrib = self.lot_to_contribution(lot, reactor_weight=weight)
            if contrib is not None:
                seen.add(lot_key)
                contribs.append(contrib)
        contribs.sort(key=lambda c: c.canonical_key())
        return tuple(contribs)

    def reduce_contributions(self, contributions: Sequence[ReactorContribution]) -> QuantizedEnergyLedger:
        if not contributions:
            q0 = self._quantize_energy(ZERO_DEC)
            f0 = self._quantize_flow(ZERO_DEC)
            return QuantizedEnergyLedger(
                active_lot_count=0,
                total_energy_kj=q0,
                total_flow_nm3=f0,
                weighted_lhv_kj_nm3=q0,
                total_tar_mass_g=q0,
                mean_tar_g_nm3=q0,
                reactor_subtotals=(),
                lot_keys=(),
            )

        ordered = sorted(contributions, key=lambda c: c.canonical_key())
        by_reactor: dict[str, list[ReactorContribution]] = {}
        for item in ordered:
            by_reactor.setdefault(item.reactor_id, []).append(item)

        subtotals: list[ReactorEnergySubtotal] = []
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            for reactor_id in sorted(by_reactor.keys()):
                rows = by_reactor[reactor_id]
                r_energy = self._quantize_energy(self.balanced_tree_sum([c.energy_kj for c in rows]))
                r_flow = self._quantize_flow(self.balanced_tree_sum([c.flow_nm3 for c in rows]))
                r_tar = self._quantize_energy(self.balanced_tree_sum([c.tar_mass_g for c in rows]))
                r_temp = self._quantize_energy(self.balanced_tree_sum([c.bed_temp_weighted for c in rows]))
                if r_flow > ZERO_DEC:
                    r_lhv = self._quantize_energy(r_energy / r_flow)
                    r_mean_tar = self._quantize_energy(r_tar / r_flow)
                    r_mean_temp = self._quantize_energy(r_temp / r_flow)
                else:
                    r_lhv = self._quantize_energy(ZERO_DEC)
                    r_mean_tar = self._quantize_energy(ZERO_DEC)
                    r_mean_temp = self._quantize_energy(ZERO_DEC)
                subtotals.append(
                    ReactorEnergySubtotal(
                        reactor_id=reactor_id,
                        active_lot_count=len(rows),
                        total_energy_kj=r_energy,
                        total_flow_nm3=r_flow,
                        weighted_lhv_kj_nm3=r_lhv,
                        mean_tar_g_nm3=r_mean_tar,
                        mean_bed_temp_c=r_mean_temp,
                    )
                )

            total_energy = self._quantize_energy(
                self.balanced_tree_sum([sub.total_energy_kj for sub in subtotals])
            )
            total_flow = self._quantize_flow(
                self.balanced_tree_sum([sub.total_flow_nm3 for sub in subtotals])
            )
            total_tar = self._quantize_energy(
                self.balanced_tree_sum([c.tar_mass_g for c in ordered])
            )
            if total_flow > ZERO_DEC:
                weighted_lhv = self._quantize_energy(total_energy / total_flow)
                mean_tar = self._quantize_energy(total_tar / total_flow)
            else:
                weighted_lhv = self._quantize_energy(ZERO_DEC)
                mean_tar = self._quantize_energy(ZERO_DEC)

        lot_keys = tuple(f"{c.reactor_id}:{c.lot_id}" for c in ordered)
        return QuantizedEnergyLedger(
            active_lot_count=len(ordered),
            total_energy_kj=total_energy,
            total_flow_nm3=total_flow,
            weighted_lhv_kj_nm3=weighted_lhv,
            total_tar_mass_g=total_tar,
            mean_tar_g_nm3=mean_tar,
            reactor_subtotals=tuple(subtotals),
            lot_keys=lot_keys,
        )

    def reduce_lots(
        self,
        lots: Iterable[SyngasLotRecord],
        reactor_weights: Mapping[str, float] | None = None,
    ) -> QuantizedEnergyLedger:
        contribs = self.build_contributions(lots, reactor_weights=reactor_weights)
        return self.reduce_contributions(contribs)

    def merge_contribution_shards(
        self,
        shards: Sequence[Sequence[ReactorContribution]],
    ) -> QuantizedEnergyLedger:
        deduped: dict[tuple[str, str], ReactorContribution] = {}
        for shard in shards:
            for item in shard:
                deduped[(item.reactor_id, item.lot_id)] = item
        ordered = sorted(deduped.values(), key=lambda c: c.canonical_key())
        return self.reduce_contributions(ordered)

    def retract_contributions(
        self,
        all_contributions: Sequence[ReactorContribution],
        retract_lot_keys: Iterable[str],
    ) -> RetractionReceipt:
        retract_set = set(retract_lot_keys)
        kept: list[ReactorContribution] = []
        removed: list[ReactorContribution] = []
        for item in sorted(all_contributions, key=lambda c: c.canonical_key()):
            key = f"{item.reactor_id}:{item.lot_id}"
            if key in retract_set or item.lot_id in retract_set or item.reactor_id in retract_set:
                removed.append(item)
            else:
                kept.append(item)
        removed_energy = self._quantize_energy(self.balanced_tree_sum([c.energy_kj for c in removed]))
        removed_flow = self._quantize_flow(self.balanced_tree_sum([c.flow_nm3 for c in removed]))
        remaining_ledger = self.reduce_contributions(kept)
        removed_keys = tuple(f"{c.reactor_id}:{c.lot_id}" for c in removed)
        return RetractionReceipt(
            retracted_lot_keys=removed_keys,
            remaining_ledger=remaining_ledger,
            energy_removed_kj=removed_energy,
            flow_removed_nm3=removed_flow,
        )
