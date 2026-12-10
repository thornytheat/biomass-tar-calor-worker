# System Design: Biomass Gasifier Tar-Cracking Caloric Alignment

## 1. Engineering Objectives

Multi-reactor biomass gasifier telemetry arrives asynchronously across parallel analyzers (e.g., `GF-A1` through `GF-D4`), often split into arbitrary micro-batches, interleaved with nitrogen purge cycles, or padded to fixed transport frames. This system guarantees that:

1. **Causal isolation**: Measurements observed after `window_cutoff_ts` (or before `window_start_ts`) never enter current-window statistics, energy ledgers, or model updates.
2. **Strict zero-contribution masking**: Purge-nitrogen frames (`is_purge_n2=true`), transport padding slots (`is_padding=true`), and non-finite/non-positive flow samples contribute strictly zero to sample counts, moments, kilojoule sums, and gradients.
3. **Partition & ordering invariance**: Processing the same feedstock cohort as single-item micro-batches, medium micro-batches, full batches, shuffled batches, reverse reactor shards, or mask-padded streams yields identical quantized energy ledgers and matching model weights.
4. **Transactional rollback & fencing**: SQLite WAL checkpoint commits enforce optimistic locking (`BEGIN IMMEDIATE`) and idempotent `batch_key` semantics. Any rollback or late-reactor retraction advances the monotonic `policy_version`, purging pending gradient shards and rejecting stale policy submissions across downstream services.

## 2. Module Dependency Graph (DAG)

Cross-subpackage imports are restricted strictly to public `contracts.py` and `service.py` facades:

```
syngas_lot_reader
   ├──> tar_caloric_align
   ├──> reactor_shard_sum ──> slag_outlier_gate
   │          │                      │
   │          └──────────┬───────────┘
   │                     ▼
   └───────────> catalyst_step_acc ──> gasifier_ckpt_db
                                              │
                                              ▼
                                      calor_replay_probe
```

- `pipeline.py` wires the six runtime modules into a cohesive commit/rollback/retract transaction boundary.
- `http_api.py` wraps `GasifierCalorPipeline` inside `GasifierApiRouter` and `ThreadingHTTPServer`.
- `cli.py` provides `demo`, `bench`, `fault-replay`, and `serve`.

## 3. Numerical Stability Decisions

### 3.1 Shift-Anchored Centered Moments (`tar_caloric_align`)

Raw gasifier bed temperatures (`~850°C`) or offset-encoded telemetry (`1e9 + delta`) suffer severe precision loss under naive second-moment formulas (`E[x^2] - E[x]^2`). Each shard computes sufficient statistics relative to a per-channel decimal anchor `(count, anchor, sum_delta, sum_sq_delta)` at 34-digit precision. Merging two shards rebases both onto `min(anchor_left, anchor_right)` via exact shift identities, making merge order associative and commutative. When a channel has variance below `variance_floor` or a reactor shard has zero active lots, standardized features evaluate cleanly to `0.0` without `NaN` or division errors.

### 3.2 Max-Shifted Exponential Normalization (`tar_caloric_align`, `slag_outlier_gate`)

Extreme tar concentration surges or thermal deviation scores (e.g., `+10000` or `-10000`) overflow standard exponentials. Both tar-surge confidence scaling and reactor thermal risk normalization subtract the cohort maximum before exponentiation and clamp sub-underflow gaps (`< -700`) to `0.0`, falling back to a uniform distribution if the denominator vanishes.

### 3.3 Exact 28-Digit Quantized Balanced Tree Reduction (`reactor_shard_sum`)

Active lot energy (`lhv_kj_nm3 * flow_nm3_h * reactor_weight`), flow, and tar mass are quantized under 28-digit `Decimal` half-even rounding, sorted canonically by `(reactor_id, observed_ts, lot_id)`, and summed via pairwise balanced binary-tree reduction. Late-lot retraction removes retracted keys and re-reduces the canonical leaf set so the post-retraction ledger matches a clean run bit-for-bit.

### 3.4 Micro-Batch Gradient Accumulation & Fencing (`catalyst_step_acc`)

Each micro-batch emits a `MicroBatchGradShard` holding exact `Decimal` sums of weighted feature gradients, bias gradient, squared loss, and total flow weight. `finalize_step()` sorts pending shards canonically, normalizes by total weight, adds L2 weight decay, enforces the L2 norm cap `max_grad_norm`, applies catalyst-aging learning-rate decay `base_lr / (1 + aging_decay * step)`, and commits the updated `CalorificModelState`. Every operation verifies `policy_version` equality against the active epoch.

### 3.5 SQLite WAL Checkpointing & Isolation (`gasifier_ckpt_db`)

All mutations run inside `BEGIN IMMEDIATE` transactions with `PRAGMA foreign_keys = ON` and `PRAGMA journal_mode = WAL` (for file-backed databases). Commits verify `expected_version` against the latest row in `gasifier_versions`, reject submissions carrying a stale `policy_version`, and enforce idempotency on `reactor_batches(batch_key, payload_digest)`. Rollback and retraction record a new active checkpoint row, mark invalidated batches, and increment `policy_version` monotonically so stale workers are fenced out across `slag_outlier_gate` and `catalyst_step_acc`.

Every mutation leaves exactly one `active` row in `gasifier_versions`. Retraction of a non-tail batch carries the newest still-valid posting forward ("next batch continues from the last valid posting") instead of rewinding the head to a stale parent snapshot. A committed batch stores a frozen receipt, so an idempotent replay returns the original response verbatim without creating a version, even after the live row has been superseded. Missing-key and duplicate retractions raise distinct typed errors (`BatchNotFoundError`, `BatchAlreadyRetractedError`) and never rewrite the active checkpoint.

### 3.6 Overlap-Safe Parallel Commit (`pipeline`)

Independent reactor groups submit concurrently. Preparation (reader masking, anchor moments, exact reduction, alignment) is pure and runs without shared mutable state, so it parallelizes freely. The read-head → gate → step → commit tail is guarded by a per-process lock, keeping the ledger's optimistic `expected_version` compare-and-set as the cross-process arbiter: when another writer's rollback or retraction lands first, the loser re-bases on the freshly committed head (or, on a policy bump, recomputes under the live epoch) rather than publishing weights derived from a stale parent. This keeps serial-equivalent stability while still allowing parallel throughput.

## 4. Phase-2 Extension Roadmap

- **Feedstock-conditioned multi-head parameters**: Support per-feedstock parameter vectors with shared thermal calibration statistics.
- **Persistent slagging trend windows**: Aggregate `slag_holds` across shifts to trigger preventive catalyst regeneration schedules.
- **Compacted replay logs**: Serialize canonical lot digests and version deltas for deterministic multi-site auditing.
