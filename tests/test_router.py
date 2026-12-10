import sys
from pathlib import Path
SUB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SUB_DIR / "src"))
from router import NbaQaRouter

def test_tdd1_non_catalog_clip_id_triggers_fallback():
    r = NbaQaRouter(SUB_DIR / "catalog.json")
    out = r.validate_decision({"clip_id": "HALLUCINATED_CLIP_999"}, t0=0.0)
    assert out["clip_id"] == "FALLBACK_01"
    assert out["fallback"] is True
    assert out["layer"] == "fallback"

def test_tdd2_empty_input_bypasses_llm_to_fallback():
    r = NbaQaRouter(SUB_DIR / "catalog.json")
    called = 0
    r._call_llm_selector = lambda *a, **k: (called := called + 1)
    res = r.route("", mode="llm")
    assert res["clip_id"] == "FALLBACK_01" and res["fallback"] is True
    assert called == 0
