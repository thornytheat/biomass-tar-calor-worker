# Data Contracts & Interface Specification

## 1. Input Lot Schema (`SyngasLotRecord`)

Each gasifier syngas analyzer observation must provide the following fields:

| Field | Type | Constraints / Semantics |
| --- | --- | --- |
| `lot_id` | `str` | Non-empty unique lot identifier within a reactor. |
| `reactor_id` | `str` | Non-empty gasifier unit code (e.g., `GF-A1`). |
| `observed_ts` | `int` | Unix epoch seconds; gated by `[window_start_ts, window_cutoff_ts]`. |
| `co_frac` | `float` | Dry syngas CO mole fraction (%), finite. |
| `h2_frac` | `float` | Dry syngas H2 mole fraction (%), finite. |
| `ch4_frac` | `float` | Dry syngas CH4 mole fraction (%), finite. |
| `bed_temp_c` | `float` | Catalytic tar-cracking bed temperature (°C), finite. |
| `tar_load_g_nm3` | `float` | Residual tar concentration (g/Nm³), finite and `>= 0`. |
| `lhv_kj_nm3` | `float` | Observed lower heating value (kJ/Nm³), finite. |
| `flow_nm3_h` | `float` | Volumetric syngas flow weight (Nm³/h), must exceed `min_flow_nm3_h` for active lots. |
| `is_purge_n2` | `bool` | Optional (default `false`); `true` excludes the frame with zero contribution. |
| `is_padding` | `bool` | Optional (default `false`); `true` excludes the frame with zero contribution. |
| `feedstock_tag` | `str` | Optional feedstock label (default `straw_pellet`). |

Canonical ordering key across all modules: `(reactor_id, observed_ts, lot_id)`.

## 2. SQLite Checkpoint Schema (`gasifier_ckpt_db`)

1. **`gasifier_versions`**:
   - `version INTEGER PRIMARY KEY`
   - `policy_version INTEGER NOT NULL`
   - `batch_key TEXT NOT NULL`
   - `status TEXT NOT NULL` (`active`, `superseded`, `retracted`)
   - `weighted_lhv_kj_nm3 TEXT NOT NULL` (exact 9-decimal quantized string)
   - `total_energy_kj TEXT NOT NULL`
   - `total_flow_nm3 TEXT NOT NULL`
   - `active_lot_count INTEGER NOT NULL`
   - `model_state_json TEXT NOT NULL`
   - `created_at_ms INTEGER NOT NULL`
   - `parent_version INTEGER NOT NULL`
2. **`reactor_batches`**:
   - `batch_key TEXT PRIMARY KEY`
   - `version INTEGER NOT NULL REFERENCES gasifier_versions(version)`
   - `policy_version INTEGER NOT NULL`
   - `payload_digest TEXT NOT NULL` (SHA-256 of canonical active lots)
   - `status TEXT NOT NULL` (`committed`, `rolled_back`, `retracted`)
   - `lot_keys_json TEXT NOT NULL`
   - `retract_reason TEXT`
   - `receipt_json TEXT` (frozen JSON receipt of the original commit, returned verbatim on idempotent replay)
3. **`slag_holds`**:
   - `hold_id INTEGER PRIMARY KEY AUTOINCREMENT`
   - `version INTEGER NOT NULL REFERENCES gasifier_versions(version)`
   - `reactor_id TEXT NOT NULL`
   - `policy_version INTEGER NOT NULL`
   - `attenuation_weight REAL NOT NULL`
   - `quarantined INTEGER NOT NULL`
   - `reason TEXT NOT NULL`

## 3. HTTP Endpoints

### `GET /healthz`
Returns HTTP `200` with `status`, `service`, `latest_version`, `active_policy_version`, `pending_accumulator_lots`, and `slag_holds_count`.

### `GET /routes`
Returns HTTP `200` with the array of route descriptors.

### `GET /api/v1/gasifier/versions`
Returns HTTP `200` with `versions` (ordered list of checkpoint rows) and `active_policy_version`.

### `POST /api/v1/gasifier/commit`
Request JSON:
```json
{
  "batch_key": "shift-09-b1",
  "window_start_ts": 1733702400,
  "window_cutoff_ts": 1733706000,
  "policy_version": 1,
  "expected_version": 0,
  "micro_batch_size": 4,
  "lots": []
}
```
Responses:
- `200 OK`: Commit result with `idempotent_replay`, `version`, `reader`, `alignment`, `ledger`, `slag_gate`, `catalyst_step`.
  Re-submitting an already-committed `batch_key` with the identical canonical payload replays the originally stored receipt (including its `version`) with `idempotent_replay=true`, regardless of `micro_batch_size`, lot ordering, or a now-stale `expected_version`, and creates **no** new version. A replay whose key was later rolled back or retracted returns `409` `BatchNotActiveError`.
- `400 Bad Request`: Invalid payload or missing required fields.
- `409 Conflict`: `VersionConflictError`, `IdempotencyMismatchError`, `StalePolicyVersionError`, or `PolicyFenceError`.

### `POST /api/v1/gasifier/rollback`
Request JSON: `{"target_version": 0, "reason": "sensor_drift"}`.
Returns `200 OK` with `rolled_back_to_version`, `new_checkpoint_version`, `new_policy_version`, `restored_model_state`, `invalidated_batch_keys`.

### `POST /api/v1/gasifier/retract`
Request JSON: `{"batch_key": "shift-09-b1", "reason": "late_analyzer_fault"}`.
Returns `200 OK` with `retracted_batch_key`, `new_checkpoint_version`, `new_policy_version`, `restored_model_state`, `retracted_lot_keys`.
Retracting a non-tail batch carries the newest still-valid posting forward rather than rewinding to a stale parent; retracting the tail restores its parent snapshot.

Retraction errors are distinct and never mutate the active checkpoint:
- `404 Not Found` `BatchNotFoundError` — the `batch_key` was never committed.
- `409 Conflict` `BatchAlreadyRetractedError` — the `batch_key` was already retracted.
- `409 Conflict` `BatchNotRetractableError` — the `batch_key` was rolled back and is no longer retractable.

## 4. CLI Contract

`python3 -m biomass_tar_calor.cli <command>`:
- `demo [--sample PATH]`: Emits structured JSON shift diagnostics and multi-mode parity summary.
- `bench [--items N] [--batches M]`: Emits throughput (`throughput_lots_per_sec`), `p95_ms`, and `peak_memory_kb`.
- `fault-replay [--items N]`: Verifies 6-topology parity, stale policy rejection, exact late-reactor retraction, rollback accumulator isolation, idempotent replay, and `tracemalloc` linear memory scaling; exits `0` iff all checks pass.
- `serve [--host HOST] [--port PORT] [--db PATH]`: Launches `ThreadingHTTPServer`.

## 5. Planned Phase-2 Contract Additions

- Optional `feedstock_priors` field in `/api/v1/gasifier/commit` for feedstock-specific regularization.
- Read-only `GET /api/v1/gasifier/slag-holds` query endpoint with reactor and policy filters.
