#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NBA QA · FastAPI Sunucusu (src/app.py)
YZM301 Ödev 9 ("Decision, not Generate"):
- /api/ask ucu YALNIZCA karar nesnesini döndürür (üretilmiş metin/video alanı yoktur).
- Oynatılan her klip doğrudan catalog.json kaydından okunur.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from .router import NbaQaRouter
except ImportError:
    from router import NbaQaRouter

ROOT_DIR = Path(__file__).resolve().parent.parent
INDEX_HTML_PATH = ROOT_DIR / "index.html"
CATALOG_PATH = ROOT_DIR / "catalog.json"
ASSETS_DIR = ROOT_DIR / "assets"

app = FastAPI(title="NBA QA", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

router_engine = NbaQaRouter(catalog_path=CATALOG_PATH)


class AskRequest(BaseModel):
    query: str = Field(default="", description="Kullanıcının basketbol sorusu")
    mode: str = Field(default="hybrid", description="keyword | hybrid | llm")


@app.get("/")
def serve_index() -> FileResponse:
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html bulunamadı.")
    return FileResponse(INDEX_HTML_PATH)


@app.get("/catalog.json")
def serve_catalog_file() -> FileResponse:
    return FileResponse(CATALOG_PATH, media_type="application/json")


@app.get("/api/catalog")
def get_catalog() -> JSONResponse:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    return JSONResponse(raw)


@app.post("/api/ask")
def ask_decision(req: AskRequest) -> dict[str, Any]:
    mode = req.mode if req.mode in ("keyword", "hybrid", "llm") else "hybrid"
    return router_engine.route(query=req.query, mode=mode)


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"NBA QA calisiyor -> http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)
