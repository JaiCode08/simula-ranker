"""Small JSON-only web demo for CTR prediction and candidate ranking."""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = Path(__file__).resolve().parent
TEST_DATA_DIR = DEMO_DIR / "test_data"
sys.path.insert(0, str(ROOT))

from src.config import DATASET_DIR, MODEL_DIR  # noqa: E402
from src.ranker import (  # noqa: E402
    ArtifactCTRScorer,
    CANDIDATE_FEATURES,
    CandidateRanker,
    RankingConfig,
    RankingInputError,
    load_character_catalog,
)


class DemoInputError(ValueError):
    """Raised for JSON input that does not match a demo contract."""


def load_example(name: str) -> dict[str, Any]:
    return json.loads((TEST_DATA_DIR / name).read_text(encoding="utf-8"))


def example_for(flow: str) -> dict[str, Any]:
    filename = "predict_impression.json" if flow == "predict" else "rank_candidates.json"
    return load_example(filename)


def require_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DemoInputError(f"{name} must be a JSON object")
    return value


def missing_keys(value: dict[str, Any], keys: list[str]) -> list[str]:
    return [key for key in keys if key not in value or value[key] is None]


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


class DemoService:
    def __init__(self) -> None:
        self.scorer = ArtifactCTRScorer.load(MODEL_DIR)
        catalog = load_character_catalog(DATASET_DIR / "characters.csv")
        self.ranker = CandidateRanker(
            self.scorer,
            character_catalog=catalog,
            config=RankingConfig(exploration_share=0.10),
        )

    @staticmethod
    def _validate_context(context: Any) -> dict[str, Any]:
        context = require_object(context, "context")
        required = ["character_id", "conversation_turn"]
        missing = missing_keys(context, required)
        if "hour" not in context and "hour_dt" not in context:
            missing.append("hour_dt (or hour)")
        if missing:
            raise DemoInputError(f"context is missing required fields: {', '.join(missing)}")
        return context

    def predict(self, payload: Any) -> dict[str, Any]:
        payload = require_object(payload, "request")
        context = self._validate_context(payload.get("context"))
        impression = require_object(payload.get("impression"), "impression")
        missing = missing_keys(impression, CANDIDATE_FEATURES)
        if missing:
            raise DemoInputError(f"impression is missing model fields: {', '.join(missing)}")

        try:
            enriched = self.ranker._enrich_context(context)
            frame = self.ranker._build_scoring_frame(enriched, [impression])
            raw, calibrated = self.scorer.score(frame)
        except (KeyError, TypeError, ValueError, RankingInputError) as exc:
            raise DemoInputError(str(exc)) from exc

        return {
            "prediction": {
                "raw_pctr": float(raw[0]),
                "p_click": float(calibrated[0]),
                "p_no_click": float(1.0 - calibrated[0]),
                "calibrated": True,
            },
            "model": {
                "name": "CatBoost + isotonic calibration",
                "model_version": "ctr-catboost-1",
                "calibration_version": "isotonic-1",
            },
            "character_known": bool(enriched["_character_known"]),
        }

    def rank(self, payload: Any) -> dict[str, Any]:
        payload = require_object(payload, "request")
        context = self._validate_context(payload.get("context"))
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise DemoInputError("candidates must be a non-empty JSON array")
        if any(not isinstance(candidate, dict) for candidate in candidates):
            raise DemoInputError("every candidate must be a JSON object")

        try:
            ranked = self.ranker.rank(
                context,
                candidates,
                exploration_enabled=bool(payload.get("exploration_enabled", False)),
                request_id=str(payload.get("request_id", "demo_request")),
                include_ineligible=True,
            )
        except (KeyError, TypeError, ValueError, RankingInputError) as exc:
            raise DemoInputError(str(exc)) from exc

        eligible = [item for item in ranked if item["eligible"]]
        return {
            "winner": eligible[0] if eligible else None,
            "summary": {
                "candidate_count": len(candidates),
                "eligible_count": len(eligible),
                "excluded_count": len(ranked) - len(eligible),
                "exploration_enabled": bool(payload.get("exploration_enabled", False)),
            },
            "ranked_candidates": ranked,
        }


class DemoHandler(BaseHTTPRequestHandler):
    service: DemoService
    server_version = "SimulaDemo/1.0"

    def do_GET(self) -> None:  # noqa: N802
        route = self.path.split("?", 1)[0]
        files = {
            "/": DEMO_DIR / "index.html",
            "/index.html": DEMO_DIR / "index.html",
            "/app.js": DEMO_DIR / "app.js",
            "/styles.css": DEMO_DIR / "styles.css",
            "/test_data/predict_impression.json": TEST_DATA_DIR / "predict_impression.json",
            "/test_data/rank_candidates.json": TEST_DATA_DIR / "rank_candidates.json",
        }
        path = files.get(route)
        if path is None or not path.is_file():
            self._json_response(404, {"error": "Not found"})
            return
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802
        route = self.path.split("?", 1)[0]
        flow = "predict" if route == "/api/predict" else "rank" if route == "/api/rank" else None
        if flow is None:
            self._json_response(404, {"error": "Not found"})
            return
        try:
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                raise DemoInputError("Content-Type must be application/json")
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise DemoInputError("Request body must contain JSON and be under 1 MB")
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise DemoInputError(f"Invalid JSON: {exc}") from exc
            result = self.service.predict(payload) if flow == "predict" else self.service.rank(payload)
            self._json_response(200, result)
        except DemoInputError as exc:
            self._json_response(400, {
                "error": str(exc),
                "example_schema": example_for(flow),
            })
        except Exception:
            self._json_response(500, {"error": "The demo could not process this request."})

    def log_message(self, message: str, *args: Any) -> None:
        sys.stdout.write(f"[demo] {self.address_string()} {message % args}\n")

    def _json_response(self, status: int, payload: Any) -> None:
        data = json.dumps(json_safe(payload), indent=2, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    DemoHandler.service = DemoService()
    return ThreadingHTTPServer((host, port), DemoHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the JSON-only Simula Ranker demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = create_server(args.host, args.port)
    print(f"Demo ready at http://{args.host}:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping demo")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
