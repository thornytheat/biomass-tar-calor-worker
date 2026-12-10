from __future__ import annotations

import io
import json
from pathlib import Path
import threading
import unittest
from urllib.request import Request, urlopen

from biomass_tar_calor.cli import main as cli_main
from biomass_tar_calor.http_api import GasifierApiRouter, build_http_server
from biomass_tar_calor.pipeline import GasifierCalorPipeline


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = GasifierCalorPipeline(db_path=":memory:")
        self.router = GasifierApiRouter(self.pipeline)
        sample_path = Path(__file__).resolve().parents[1] / "sample_data" / "woodchip_run.json"
        self.sample_payload = json.loads(sample_path.read_text(encoding="utf-8"))

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_catalog(self) -> None:
        code_h, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_policy_version"], 1)

        code_r, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/v1/gasifier/commit", paths)
        self.assertIn("/api/v1/gasifier/rollback", paths)
        self.assertIn("/api/v1/gasifier/retract", paths)

    def test_commit_versions_retract_and_rollback_routes(self) -> None:
        commit_body = {
            "batch_key": "api-wc-01",
            "window_start_ts": self.sample_payload["window_start_ts"],
            "window_cutoff_ts": self.sample_payload["window_cutoff_ts"],
            "lots": self.sample_payload["lots"],
        }
        code_c, committed = self.router.dispatch("POST", "/api/v1/gasifier/commit", commit_body)
        self.assertEqual(code_c, 200)
        self.assertEqual(committed["version"]["version"], 1)
        self.assertFalse(committed["idempotent_replay"])

        code_idem, replay = self.router.dispatch("POST", "/api/v1/gasifier/commit", commit_body)
        self.assertEqual(code_idem, 200)
        self.assertTrue(replay["idempotent_replay"])

        code_v, versions = self.router.dispatch("GET", "/api/v1/gasifier/versions")
        self.assertEqual(code_v, 200)
        self.assertEqual(len(versions["versions"]), 2)

        code_ret, retracted = self.router.dispatch(
            "POST", "/api/v1/gasifier/retract", {"batch_key": "api-wc-01", "reason": "api_test"}
        )
        self.assertEqual(code_ret, 200)
        self.assertEqual(retracted["new_policy_version"], 2)

        code_rb, rolled = self.router.dispatch(
            "POST", "/api/v1/gasifier/rollback", {"target_version": 0, "reason": "reset_test"}
        )
        self.assertEqual(code_rb, 200)
        self.assertEqual(rolled["new_policy_version"], 3)

    def test_router_conflict_and_bad_request_status_codes(self) -> None:
        code_bad, _ = self.router.dispatch("POST", "/api/v1/gasifier/commit", {"batch_key": ""})
        self.assertEqual(code_bad, 400)

        code_404, _ = self.router.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(code_404, 404)

        stale_body = {
            "batch_key": "stale-call",
            "window_start_ts": self.sample_payload["window_start_ts"],
            "window_cutoff_ts": self.sample_payload["window_cutoff_ts"],
            "policy_version": 99,
            "lots": self.sample_payload["lots"],
        }
        code_conflict, err = self.router.dispatch("POST", "/api/v1/gasifier/commit", stale_body)
        self.assertEqual(code_conflict, 409)
        self.assertEqual(err["code"], "StalePolicyVersionError")

    def test_retract_endpoint_distinguishes_missing_and_duplicate(self) -> None:
        commit_body = {
            "batch_key": "api-retract-01",
            "window_start_ts": self.sample_payload["window_start_ts"],
            "window_cutoff_ts": self.sample_payload["window_cutoff_ts"],
            "lots": self.sample_payload["lots"],
        }
        self.assertEqual(self.router.dispatch("POST", "/api/v1/gasifier/commit", commit_body)[0], 200)
        self.assertEqual(
            self.router.dispatch("POST", "/api/v1/gasifier/retract", {"batch_key": "api-retract-01"})[0], 200
        )
        _, head_before = self.router.dispatch("GET", "/api/v1/gasifier/versions")
        code_dup, dup = self.router.dispatch("POST", "/api/v1/gasifier/retract", {"batch_key": "api-retract-01"})
        self.assertEqual(code_dup, 409)
        self.assertEqual(dup["code"], "BatchAlreadyRetractedError")

        code_missing, missing = self.router.dispatch("POST", "/api/v1/gasifier/retract", {"batch_key": "ghost"})
        self.assertEqual(code_missing, 404)
        self.assertEqual(missing["code"], "BatchNotFoundError")

        _, head_after = self.router.dispatch("GET", "/api/v1/gasifier/versions")
        self.assertEqual(
            [v for v in head_before["versions"] if v["status"] == "active"],
            [v for v in head_after["versions"] if v["status"] == "active"],
        )

    def test_ephemeral_localhost_http_server_smoke(self) -> None:
        server = build_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")

            req = Request(
                f"http://127.0.0.1:{port}/api/v1/gasifier/commit",
                data=json.dumps(
                    {
                        "batch_key": "smoke-b1",
                        "window_start_ts": self.sample_payload["window_start_ts"],
                        "window_cutoff_ts": self.sample_payload["window_cutoff_ts"],
                        "lots": self.sample_payload["lots"],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=2.0) as resp2:
                self.assertEqual(resp2.status, 200)
                body = json.loads(resp2.read().decode("utf-8"))
                self.assertEqual(body["version"]["version"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=1.0)

    def test_cli_demo_and_bench_emit_valid_json(self) -> None:
        buf_demo = io.StringIO()
        orig = __import__("sys").stdout
        try:
            __import__("sys").stdout = buf_demo
            rc_demo = cli_main(["demo"])
        finally:
            __import__("sys").stdout = orig
        self.assertEqual(rc_demo, 0)
        demo_data = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_data["parity_all_invariant"])

        buf_bench = io.StringIO()
        try:
            __import__("sys").stdout = buf_bench
            rc_bench = cli_main(["bench", "--items", "24", "--batches", "2"])
        finally:
            __import__("sys").stdout = orig
        self.assertEqual(rc_bench, 0)
        bench_data = json.loads(buf_bench.getvalue())
        self.assertEqual(bench_data["total_lots"], 48)
        self.assertGreater(bench_data["throughput_lots_per_sec"], 0.0)

    def test_cli_fault_replay_passes(self) -> None:
        buf = io.StringIO()
        orig = __import__("sys").stdout
        try:
            __import__("sys").stdout = buf
            rc = cli_main(["fault-replay", "--items", "18"])
        finally:
            __import__("sys").stdout = orig
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["all_passed"])


if __name__ == "__main__":
    unittest.main()
