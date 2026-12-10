from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


class PolicyFenceError(ValueError):
    """Raised when a micro-batch gradient shard carries a stale policy generation."""

    def __init__(self, active_policy: int, shard_policy: int) -> None:
        self.active_policy = active_policy
        self.shard_policy = shard_policy
        super().__init__(
            f"Gradient shard policy {shard_policy} rejected; active catalyst epoch is {active_policy}"
        )


@dataclass(frozen=True)
class AccumulatorConfig:
    base_learning_rate: float = 0.08
    catalyst_aging_decay: float = 0.05
    weight_decay: float = 1e-4
    max_grad_norm: float = 5.0
    target_scale_kj: float = 5500.0
    decimal_precision: int = 28


@dataclass(frozen=True)
class CalorificModelState:
    step: int
    policy_version: int
    weights: tuple[float, float, float, float]
    bias: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "policy_version": self.policy_version,
            "weights": [round(w, 12) for w in self.weights],
            "bias": round(self.bias, 12),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CalorificModelState:
        w = raw["weights"]
        return cls(
            step=int(raw["step"]),
            policy_version=int(raw["policy_version"]),
            weights=(float(w[0]), float(w[1]), float(w[2]), float(w[3])),
            bias=float(raw["bias"]),
        )


@dataclass(frozen=True)
class MicroBatchGradShard:
    policy_version: int
    lot_count: int
    total_weight: Decimal
    grad_w_sum: tuple[Decimal, Decimal, Decimal, Decimal]
    grad_b_sum: Decimal
    squared_loss_sum: Decimal
    lot_keys: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Lossless JSON-safe encoding so committed shards can be replayed after retraction."""
        return {
            "policy_version": self.policy_version,
            "lot_count": self.lot_count,
            "total_weight": str(self.total_weight),
            "grad_w_sum": [str(v) for v in self.grad_w_sum],
            "grad_b_sum": str(self.grad_b_sum),
            "squared_loss_sum": str(self.squared_loss_sum),
            "lot_keys": list(self.lot_keys),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MicroBatchGradShard:
        weights = raw["grad_w_sum"]
        return cls(
            policy_version=int(raw["policy_version"]),
            lot_count=int(raw["lot_count"]),
            total_weight=Decimal(str(raw["total_weight"])),
            grad_w_sum=(
                Decimal(str(weights[0])),
                Decimal(str(weights[1])),
                Decimal(str(weights[2])),
                Decimal(str(weights[3])),
            ),
            grad_b_sum=Decimal(str(raw["grad_b_sum"])),
            squared_loss_sum=Decimal(str(raw["squared_loss_sum"])),
            lot_keys=tuple(str(k) for k in raw.get("lot_keys", ())),
        )


@dataclass(frozen=True)
class StepCommitOutcome:
    previous_state: CalorificModelState
    new_state: CalorificModelState
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    mean_loss: float
    accumulated_lots: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.new_state.step,
            "policy_version": self.new_state.policy_version,
            "effective_lr": round(self.effective_lr, 9),
            "raw_grad_norm": round(self.raw_grad_norm, 9),
            "clipped_grad_norm": round(self.clipped_grad_norm, 9),
            "was_clipped": self.was_clipped,
            "mean_loss": round(self.mean_loss, 9),
            "accumulated_lots": self.accumulated_lots,
            "weights": [round(w, 12) for w in self.new_state.weights],
            "bias": round(self.new_state.bias, 12),
        }
