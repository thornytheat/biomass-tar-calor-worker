from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from biomass_tar_calor.catalyst_step_acc.contracts import PolicyFenceError
from biomass_tar_calor.gasifier_ckpt_db.contracts import (
    BatchAlreadyRetractedError,
    BatchNotActiveError,
    BatchNotFoundError,
    BatchNotRetractableError,
    IdempotencyMismatchError,
    VersionConflictError,
)
from biomass_tar_calor.pipeline import GasifierCalorPipeline
from biomass_tar_calor.slag_outlier_gate.contracts import StalePolicyVersionError
from biomass_tar_calor.syngas_lot_reader.contracts import WindowPolicy

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and checkpoint status"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP routes"},
    {"method": "GET", "path": "/api/v1/gasifier/versions", "summary": "List committed checkpoint versions"},
    {"method": "POST", "path": "/api/v1/gasifier/commit", "summary": "Align, reduce, gate, and commit a reactor batch"},
    {"method": "POST", "path": "/api/v1/gasifier/rollback", "summary": "Rollback checkpoint to target version and advance policy epoch"},
    {"method": "POST", "path": "/api/v1/gasifier/retract", "summary": "Retract a committed reactor batch and isolate downstream state"},
)


class GasifierApiRouter:
    """Stateless JSON request dispatcher backed by GasifierCalorPipeline."""

    def __init__(self, pipeline: GasifierCalorPipeline) -> None:
        self.pipeline = pipeline

    def dispatch(self, method: str, raw_path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                status = self.pipeline.current_status()
                return HTTPStatus.OK, {"status": "ok", "service": "biomass_tar_calor", **status}

            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)}

            if verb == "GET" and path == "/api/v1/gasifier/versions":
                versions = self.pipeline.list_versions()
                return HTTPStatus.OK, {
                    "versions": versions,
                    "active_policy_version": self.pipeline.slag_gate.active_policy_version,
                }

            if verb == "POST" and path == "/api/v1/gasifier/commit":
                return self._handle_commit(body or {})

            if verb == "POST" and path == "/api/v1/gasifier/rollback":
                return self._handle_rollback(body or {})

            if verb == "POST" and path == "/api/v1/gasifier/retract":
                return self._handle_retract(body or {})

            return HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {verb} {path}"}

        except BatchNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc), "code": exc.code, "batch_key": exc.batch_key}
        except (BatchAlreadyRetractedError, BatchNotRetractableError) as exc:
            return HTTPStatus.CONFLICT, {
                "error": str(exc), "code": exc.code, "batch_key": exc.batch_key,
                "status": getattr(exc, "status", None),
            }
        except BatchNotActiveError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": exc.code, "batch_key": exc.batch_key}
        except (VersionConflictError, IdempotencyMismatchError, StalePolicyVersionError, PolicyFenceError) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": type(exc).__name__}
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": type(exc).__name__}

    def _handle_commit(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_key = str(payload.get("batch_key", "")).strip()
        if not batch_key:
            raise ValueError("batch_key is required")
        lots = payload.get("lots")
        if not isinstance(lots, list):
            raise ValueError("lots must be a JSON list")
        if "window_cutoff_ts" not in payload:
            raise ValueError("window_cutoff_ts is required")
        window_policy = WindowPolicy(
            window_start_ts=None if payload.get("window_start_ts") is None else int(payload["window_start_ts"]),
            window_cutoff_ts=int(payload["window_cutoff_ts"]),
        )
        submitted_policy = (
            None if payload.get("policy_version") is None else int(payload["policy_version"])
        )
        expected_version = (
            None if payload.get("expected_version") is None else int(payload["expected_version"])
        )
        micro_batch_size = int(payload.get("micro_batch_size", 4))

        res = self.pipeline.commit_micro_batches(
            batch_key=batch_key,
            raw_lots=lots,
            window_policy=window_policy,
            submitted_policy_version=submitted_policy,
            expected_version=expected_version,
            micro_batch_size=micro_batch_size,
        )
        return HTTPStatus.OK, res.to_dict()

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if "target_version" not in payload:
            raise ValueError("target_version is required")
        target_version = int(payload["target_version"])
        reason = str(payload.get("reason", "api_rollback")).strip() or "api_rollback"
        report = self.pipeline.rollback_version(target_version=target_version, reason=reason)
        return HTTPStatus.OK, report.to_dict()

    def _handle_retract(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_key = str(payload.get("batch_key", "")).strip()
        if not batch_key:
            raise ValueError("batch_key is required")
        reason = str(payload.get("reason", "api_retraction")).strip() or "api_retraction"
        report = self.pipeline.retract_batch(batch_key=batch_key, reason=reason)
        return HTTPStatus.OK, report.to_dict()


def build_http_server(
    host: str,
    port: int,
    pipeline: GasifierCalorPipeline,
) -> ThreadingHTTPServer:
    router = GasifierApiRouter(pipeline)

    class GasifierRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            code, payload = router.dispatch("GET", self.path)
            self._send_json(code, payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
                return
            code, payload = router.dispatch("POST", self.path, body)
            self._send_json(code, payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), GasifierRequestHandler)
    server.daemon_threads = True
    return server
