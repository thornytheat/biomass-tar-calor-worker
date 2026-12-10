> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Biomass Gasifier Tar-Cracking Caloric Alignment (`biomass_tar_calor`)

A standalone Python 3.11 standard-library engine for multi-reactor biomass gasifier syngas alignment, exact kilojoule shard aggregation, slagging outlier gating, micro-batch calorific-value parameter accumulation, and transactional SQLite checkpointing.

## Quickstart

Run the full test suite and local diagnostic CLI directly with Python 3.11 (zero third-party dependencies):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

Run the built-in CLI subcommands:

```bash
PYTHONPATH=src python3 -m biomass_tar_calor.cli demo
PYTHONPATH=src python3 -m biomass_tar_calor.cli bench --items 180 --batches 5
PYTHONPATH=src python3 -m biomass_tar_calor.cli fault-replay --items 36
PYTHONPATH=src python3 -m biomass_tar_calor.cli serve --host 127.0.0.1 --port 8080
```

## Architecture & Domain Subpackages

The codebase is organized as a strict directed acyclic graph of seven independent domain subpackages under `src/biomass_tar_calor/`, orchestrated by `pipeline.py`, `http_api.py`, and `cli.py`:

| Subpackage | Responsibility |
| --- | --- |
| `syngas_lot_reader` | Gasifier analyzer ingestion, causal run-window cutoff, purge-N2/padding mask exclusion, and canonical `(reactor_id, observed_ts, lot_id)` ordering. |
| `tar_caloric_align` | Shift-anchored centered standardization for CO/H2/CH4 mole fractions and cracking bed temperature, zero-variance/empty-reactor guards, and extreme tar-surge confidence scaling. |
| `reactor_shard_sum` | Fixed-precision 28-digit `Decimal` quantized kilojoule balanced binary-tree reduction across reactor shards with exact late-lot retraction. |
| `slag_outlier_gate` | Per-reactor slagging/bridging detection, overflow-safe extreme thermal risk normalization, smooth attenuation/quarantine weights, and policy-version fencing. |
| `catalyst_step_acc` | Micro-batch calorific-value linear model gradient accumulation, L2 gradient norm cap, catalyst-aging learning-rate decay, and epoch fencing. |
| `gasifier_ckpt_db` | SQLite WAL checkpoint ledger (`gasifier_versions`, `reactor_batches`, `slag_holds`) using `BEGIN IMMEDIATE` optimistic locking, idempotent batch keys, retraction, and rollback. |
| `calor_replay_probe` | Multi-topology parity verifier (single-item, micro-batch, full-batch, shuffled, multi-reactor, purge-padded), `tracemalloc` linear-memory probe, and fault replay harness. |

## HTTP API Reference

When running `serve`, the service exposes JSON endpoints over `ThreadingHTTPServer`:

- `GET /healthz` — Service liveness, latest checkpoint version, active policy generation, and pending accumulator count.
- `GET /routes` — Structured catalog of supported endpoints.
- `GET /api/v1/gasifier/versions` — Ordered history of committed, superseded, and retracted checkpoint versions.
- `POST /api/v1/gasifier/commit` — Run causal slicing, alignment, exact reduction, slag gating, gradient step, and transactional checkpoint commit (`batch_key`, `lots`, `window_cutoff_ts`). Same `batch_key` + identical payload replays the stored receipt with no new version, independent of micro-batch size or ordering.
- `POST /api/v1/gasifier/rollback` — Roll back to a prior `target_version`, advance monotonic `policy_version`, and reset downstream accumulators.
- `POST /api/v1/gasifier/retract` — Retract a committed `batch_key`, carry the newest still-valid posting forward, and advance the active policy generation. Missing keys return `404 BatchNotFoundError`; duplicates return `409 BatchAlreadyRetractedError`; neither rewrites the active version.

## Roadmap & Phase-2 Extension Points

1. **Multi-feedstock stratified models**: Extend `catalyst_step_acc` to maintain separate regularized parameter heads per `feedstock_tag` (straw pellet, woodchip, rice husk) with shared bed-temperature calibration priors.
2. **Continuous tar-condensation drift monitor**: Add rolling windowed drift alerts over `slag_holds` history to distinguish gradual catalyst coking from abrupt grate bridging.
3. **Signed snapshot archival**: Export compacted `gasifier_versions` checkpoints into verifiable JSONL archives for cross-plant offline replay.

## Optional Docker Deployment

If you prefer running the HTTP server in a container (host port `18429` mapped to container port `8080`):

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18429/healthz
docker compose down
```
