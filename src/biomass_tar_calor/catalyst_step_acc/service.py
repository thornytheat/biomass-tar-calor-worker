from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Mapping, Sequence

from biomass_tar_calor.catalyst_step_acc.contracts import (
    AccumulatorConfig,
    CalorificModelState,
    MicroBatchGradShard,
    PolicyFenceError,
    StepCommitOutcome,
)
from biomass_tar_calor.tar_caloric_align.contracts import AlignedFeatureRow

ZERO_DEC = Decimal("0")


def _dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def compute_grad_shard_for_state(
    base_state: CalorificModelState,
    config: AccumulatorConfig,
    aligned_rows: Sequence[AlignedFeatureRow],
    policy_version: int,
    reactor_weights: Mapping[str, float] | None = None,
) -> MicroBatchGradShard:
    """Pure gradient-shard builder anchored on an explicit model state.

    Sharing no mutable accumulator state lets independent reactor groups compute
    candidate gradient shards in parallel against a snapshot of the committed head.
    """
    if policy_version != base_state.policy_version:
        raise PolicyFenceError(base_state.policy_version, policy_version)

    ordered = sorted(aligned_rows, key=lambda row: row.canonical_key())
    grad_w = [ZERO_DEC, ZERO_DEC, ZERO_DEC, ZERO_DEC]
    grad_b = ZERO_DEC
    total_w = ZERO_DEC
    sq_loss = ZERO_DEC
    used_keys: list[str] = []

    with localcontext() as ctx:
        ctx.prec = config.decimal_precision
        w_dec = [_dec(v) for v in base_state.weights]
        b_dec = _dec(base_state.bias)
        scale_dec = _dec(config.target_scale_kj)

        for row in ordered:
            gate_w = 1.0 if reactor_weights is None else float(reactor_weights.get(row.reactor_id, 1.0))
            if gate_w <= 0.0 or row.flow_nm3_h <= 0.0:
                continue
            eff_w = _dec(row.flow_nm3_h) * _dec(gate_w)
            if eff_w <= ZERO_DEC:
                continue
            x_dec = [_dec(v) for v in row.standardized_features]
            pred = b_dec + x_dec[0] * w_dec[0] + x_dec[1] * w_dec[1] + x_dec[2] * w_dec[2] + x_dec[3] * w_dec[3]
            target = _dec(row.lhv_kj_nm3) / scale_dec
            err = pred - target

            for idx in range(4):
                grad_w[idx] += eff_w * err * x_dec[idx]
            grad_b += eff_w * err
            sq_loss += eff_w * err * err
            total_w += eff_w
            used_keys.append(f"{row.reactor_id}:{row.lot_id}")

    return MicroBatchGradShard(
        policy_version=policy_version,
        lot_count=len(used_keys),
        total_weight=total_w,
        grad_w_sum=(grad_w[0], grad_w[1], grad_w[2], grad_w[3]),
        grad_b_sum=grad_b,
        squared_loss_sum=sq_loss,
        lot_keys=tuple(used_keys),
    )


def apply_grad_shards(
    base_state: CalorificModelState,
    config: AccumulatorConfig,
    shards: Sequence[MicroBatchGradShard],
    expected_policy_version: int | None = None,
) -> StepCommitOutcome:
    """Pure optimizer step: reduce shards and produce the next model state.

    The input state is never mutated, so callers may prepare candidate steps in
    parallel and only publish the winner once the checkpoint commit succeeds.
    """
    if expected_policy_version is not None and expected_policy_version != base_state.policy_version:
        raise PolicyFenceError(base_state.policy_version, expected_policy_version)

    prev = base_state
    eff_lr = config.base_learning_rate / (1.0 + config.catalyst_aging_decay * max(0, prev.step))
    pending = list(shards)
    if not pending:
        return StepCommitOutcome(
            previous_state=prev,
            new_state=prev,
            effective_lr=eff_lr,
            raw_grad_norm=0.0,
            clipped_grad_norm=0.0,
            was_clipped=False,
            mean_loss=0.0,
            accumulated_lots=0,
        )

    ordered_shards = sorted(pending, key=lambda s: s.lot_keys)
    with localcontext() as ctx:
        ctx.prec = config.decimal_precision
        tot_w = ZERO_DEC
        g_w = [ZERO_DEC, ZERO_DEC, ZERO_DEC, ZERO_DEC]
        g_b = ZERO_DEC
        tot_loss = ZERO_DEC
        total_lots = 0
        for shard in ordered_shards:
            if shard.policy_version != prev.policy_version:
                raise PolicyFenceError(prev.policy_version, shard.policy_version)
            tot_w += shard.total_weight
            for idx in range(4):
                g_w[idx] += shard.grad_w_sum[idx]
            g_b += shard.grad_b_sum
            tot_loss += shard.squared_loss_sum
            total_lots += shard.lot_count

        if tot_w <= ZERO_DEC:
            return StepCommitOutcome(
                previous_state=prev,
                new_state=prev,
                effective_lr=eff_lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                mean_loss=0.0,
                accumulated_lots=0,
            )

        mean_gw = [g_w[idx] / tot_w for idx in range(4)]
        mean_gb = g_b / tot_w
        mean_loss = float(tot_loss / tot_w)

        wd = _dec(config.weight_decay)
        w_prev = [_dec(v) for v in prev.weights]
        reg_gw = [mean_gw[idx] + wd * w_prev[idx] for idx in range(4)]

        norm_sq = mean_gb * mean_gb
        for idx in range(4):
            norm_sq += reg_gw[idx] * reg_gw[idx]
        raw_norm = float(norm_sq.sqrt()) if norm_sq > ZERO_DEC else 0.0

        max_norm = config.max_grad_norm
        if raw_norm > max_norm and max_norm > 0.0:
            clip_factor = _dec(max_norm) / norm_sq.sqrt()
            clipped_gw = [reg_gw[idx] * clip_factor for idx in range(4)]
            clipped_gb = mean_gb * clip_factor
            clipped_norm = max_norm
            was_clipped = True
        else:
            clipped_gw = reg_gw
            clipped_gb = mean_gb
            clipped_norm = raw_norm
            was_clipped = False

        lr_dec = _dec(eff_lr)
        next_w = tuple(float(w_prev[idx] - lr_dec * clipped_gw[idx]) for idx in range(4))
        next_b = float(_dec(prev.bias) - lr_dec * clipped_gb)

    new_state = CalorificModelState(
        step=prev.step + 1,
        policy_version=prev.policy_version,
        weights=(next_w[0], next_w[1], next_w[2], next_w[3]),
        bias=next_b,
    )
    return StepCommitOutcome(
        previous_state=prev,
        new_state=new_state,
        effective_lr=eff_lr,
        raw_grad_norm=raw_norm,
        clipped_grad_norm=clipped_norm,
        was_clipped=was_clipped,
        mean_loss=mean_loss,
        accumulated_lots=total_lots,
    )


class CatalystStepAccService:
    """Micro-batch calorific-model gradient accumulator with L2 cap, aging decay, and fencing."""

    def __init__(
        self,
        config: AccumulatorConfig | None = None,
        initial_state: CalorificModelState | None = None,
    ) -> None:
        self._config = config or AccumulatorConfig()
        self._state = initial_state or CalorificModelState(
            step=0,
            policy_version=1,
            weights=(0.15, 0.12, 0.08, 0.05),
            bias=1.0,
        )
        self._pending_shards: list[MicroBatchGradShard] = []
        self._seen_lot_keys: set[str] = set()

    @property
    def state(self) -> CalorificModelState:
        return self._state

    @property
    def config(self) -> AccumulatorConfig:
        return self._config

    @property
    def pending_lot_count(self) -> int:
        return sum(shard.lot_count for shard in self._pending_shards)

    def _dec(self, value: float) -> Decimal:
        return _dec(value)

    def effective_learning_rate(self, step: int | None = None) -> float:
        s = self._state.step if step is None else step
        return self._config.base_learning_rate / (1.0 + self._config.catalyst_aging_decay * max(0, s))

    def predict_lhv_kj_nm3(self, standardized_features: Sequence[float]) -> float:
        dot = math.fsum(
            self._state.weights[idx] * float(standardized_features[idx])
            for idx in range(4)
        )
        return (dot + self._state.bias) * self._config.target_scale_kj

    def reset_for_epoch(
        self,
        new_policy_version: int,
        restored_state: CalorificModelState | None = None,
    ) -> None:
        base = restored_state or self._state
        self._state = CalorificModelState(
            step=base.step,
            policy_version=new_policy_version,
            weights=base.weights,
            bias=base.bias,
        )
        self._pending_shards.clear()
        self._seen_lot_keys.clear()

    def clear_pending(self) -> None:
        self._pending_shards.clear()
        self._seen_lot_keys.clear()

    def compute_grad_shard(
        self,
        aligned_rows: Sequence[AlignedFeatureRow],
        policy_version: int,
        reactor_weights: Mapping[str, float] | None = None,
    ) -> MicroBatchGradShard:
        return compute_grad_shard_for_state(
            self._state, self._config, aligned_rows, policy_version, reactor_weights
        )

    def accumulate_shard(self, shard: MicroBatchGradShard) -> int:
        if shard.policy_version != self._state.policy_version:
            raise PolicyFenceError(self._state.policy_version, shard.policy_version)
        if shard.lot_count == 0 or shard.total_weight <= ZERO_DEC:
            return self.pending_lot_count
        overlap = [k for k in shard.lot_keys if k in self._seen_lot_keys]
        if overlap:
            raise ValueError(f"Duplicate lot keys in pending accumulator: {overlap[:3]}")
        self._pending_shards.append(shard)
        self._seen_lot_keys.update(shard.lot_keys)
        return self.pending_lot_count

    def finalize_step(self, expected_policy_version: int | None = None) -> StepCommitOutcome:
        outcome = apply_grad_shards(
            self._state, self._config, self._pending_shards, expected_policy_version
        )
        self._state = outcome.new_state
        self.clear_pending()
        return outcome
