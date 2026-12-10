#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vercel Python Serverless Karar Ucu (api/ask.py)
API anahtarlarını (GEMINI_API_KEY / OPENROUTER_API_KEY) istemciye gömmeden
sunucu tarafında güvenli çalıştırır.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from router import NbaQaRouter  # noqa: E402

_ENGINE = NbaQaRouter(catalog_path=ROOT_DIR / "catalog.json")


class handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length).decode("utf-8", errors="ignore") if length > 0 else "{}"
        try:
            payload = json.loads(body)
        except Exception:
            payload = {}
        query = str(payload.get("query", ""))
        mode = str(payload.get("mode", "hybrid"))
        if mode not in ("keyword", "hybrid", "llm"):
            mode = "hybrid"

        decision = _ENGINE.route(query=query, mode=mode)
        out = json.dumps(decision, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(out)
