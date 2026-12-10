import json
from pathlib import Path

class NbaQaRouter:
    def __init__(self, catalog_path=None):
        p = catalog_path or (Path(__file__).resolve().parent.parent / "catalog.json")
        raw = json.loads(p.read_text(encoding="utf-8"))
        self.fallback_clip_id = raw.get("fallback_clip_id", "FALLBACK_01")
        self.clips = {c["clip_id"]: c for c in raw["clips"]}
    def validate_decision(self, raw, t0=0.0):
        cid = str(raw.get("clip_id") or "")
        if cid not in self.clips:
            return {"clip_id": self.fallback_clip_id, "fallback": True, "layer": "fallback"}
        is_fb = cid == self.fallback_clip_id
        return {"clip_id": cid, "fallback": is_fb, "layer": "fallback" if is_fb else "keyword"}
    def _call_llm_selector(self, query):
        return None
    def route(self, query, mode="hybrid"):
        if not query or not str(query).strip() or len(str(query)) > 450:
            return self.validate_decision({"clip_id": self.fallback_clip_id})
        return self.validate_decision({"clip_id": self.fallback_clip_id})
