class NbaQaRouter:
    def __init__(self, catalog_path=None): pass
    def validate_decision(self, raw, t0=0.0):
        return {"clip_id": raw.get("clip_id"), "fallback": False, "layer": "llm"}
