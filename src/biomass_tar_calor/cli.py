from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any, Sequence

from biomass_tar_calor.calor_replay_probe.service import CalorReplayProbeService
from biomass_tar_calor.http_api import build_http_server
from biomass_tar_calor.pipeline import GasifierCalorPipeline
from biomass_tar_calor.syngas_lot_reader.contracts import WindowPolicy
from biomass_tar_calor.syngas_lot_reader.service import SyngasLotReaderService


def _default_sample_path() -> Path | None:
    candidate = Path(__file__).resolve().parents[2] / "sample_data" / "straw_pellet_run.json"
    return candidate if candidate.is_file() else None


def run_demo_payload(sample_file: str | None = None) -> dict[str, Any]:
    reader = SyngasLotReaderService()
    probe = CalorReplayProbeService()
    path = Path(sample_file) if sample_file else _default_sample_path()
    if path is not None and path.is_file():
        policy, lots, meta = reader.load_run_file(path)
        run_id = str(meta["run_id"])
    else:
        lots = probe.generate_synthetic_lots(24, seed=9810)
        policy = WindowPolicy(
            window_start_ts=lots[0].observed_ts,
            window_cutoff_ts=lots[-1].observed_ts,
        )
        run_id = "synthetic-demo-run"

    pipeline = GasifierCalorPipeline(db_path=":memory:")
    try:
        commit = pipeline.commit_micro_batches(
            batch_key=f"demo-{run_id}",
            raw_lots=lots,
            window_policy=policy,
            micro_batch_size=3,
        )
        parity = probe.run_parity_probe(lots, policy)
        return {
            "command": "demo",
            "run_id": run_id,
            "commit": commit.to_dict(),
            "parity_all_invariant": parity.all_invariant,
            "parity_max_weight_abs_diff": parity.max_weight_abs_diff,
        }
    finally:
        pipeline.close()


def run_bench_payload(items: int = 180, batches: int = 5) -> dict[str, Any]:
    if items <= 0 or batches <= 0:
        raise ValueError("items and batches must be positive integers")
    probe = CalorReplayProbeService()
    pipeline = GasifierCalorPipeline(db_path=":memory:")
    latencies_ms: list[float] = []
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()

    t_start = time.perf_counter()
    try:
        for idx in range(batches):
            lots = probe.generate_synthetic_lots(items, seed=100 + idx, base_ts=1733700000 + idx * 10000)
            policy = WindowPolicy(
                window_start_ts=lots[0].observed_ts,
                window_cutoff_ts=lots[-1].observed_ts + 5,
            )
            b0 = time.perf_counter()
            pipeline.commit_micro_batches(
                batch_key=f"bench-b{idx:03d}",
                raw_lots=lots,
                window_policy=policy,
                micro_batch_size=8,
            )
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)
    finally:
        total_sec = max(time.perf_counter() - t_start, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        pipeline.close()

    ordered_lat = sorted(latencies_ms)
    p95_idx = min(len(ordered_lat) - 1, int(0.95 * (len(ordered_lat) - 1) + 0.9999))
    total_lots = items * batches
    return {
        "command": "bench",
        "items_per_batch": items,
        "batches": batches,
        "total_lots": total_lots,
        "total_elapsed_ms": round(total_sec * 1000.0, 3),
        "throughput_lots_per_sec": round(total_lots / total_sec, 2),
        "p95_ms": round(ordered_lat[p95_idx], 3),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
    }


def run_fault_replay_payload(items: int = 36) -> dict[str, Any]:
    probe = CalorReplayProbeService()
    lots = probe.generate_synthetic_lots(items, seed=9810)
    policy = WindowPolicy(
        window_start_ts=lots[0].observed_ts,
        window_cutoff_ts=lots[-1].observed_ts,
    )
    fault_report = probe.run_fault_replay(lots, policy)
    mem_report = probe.run_memory_probe(sizes=(40, 120, 240))
    return {
        "command": "fault-replay",
        "fault_replay": fault_report.to_dict(),
        "memory_probe": mem_report.to_dict(),
        "all_passed": fault_report.all_passed and mem_report.linear_scaling_ok,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="biomass_tar_calor",
        description="Biomass gasifier tar-cracking caloric micro-batch shard alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run sample gasifier shift alignment and diagnostics")
    p_demo.add_argument("--sample", default=None, help="Optional path to a run JSON file")

    p_bench = sub.add_parser("bench", help="Benchmark throughput, p95 latency, and peak memory")
    p_bench.add_argument("--items", type=int, default=180, help="Lots per batch")
    p_bench.add_argument("--batches", type=int, default=5, help="Number of sequential batches")

    p_fault = sub.add_parser("fault-replay", help="Verify batch parity, retraction, fencing, and memory scaling")
    p_fault.add_argument("--items", type=int, default=36, help="Synthetic lot count for replay")

    p_serve = sub.add_parser("serve", help="Start HTTP API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("BIOMASS_CALOR_DB", ":memory:"),
        help="SQLite checkpoint path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo_payload(sample_file=args.sample), ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        print(json.dumps(run_bench_payload(items=args.items, batches=args.batches), ensure_ascii=False, indent=2))
        return 0

    if args.command == "fault-replay":
        payload = run_fault_replay_payload(items=args.items)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["all_passed"] else 1

    if args.command == "serve":
        pipeline = GasifierCalorPipeline(db_path=args.db)
        server = build_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
