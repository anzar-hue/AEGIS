"""
Pre-compute the 5 preset analyses so the demo survives Groq throttling or a Render cold start.
Run LOCALLY (needs GROQ_API_KEY and trained models), then commit backend/preset_cache.json:

    cd backend
    python build_preset_cache.py            # all presets
    python build_preset_cache.py ats-campus # one preset

The file contains model outputs only (no secrets). Re-run after changing any prompt or the math.
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    from .server import SCENARIO_PRESETS, orch
except ImportError:
    from server import SCENARIO_PRESETS, orch

OUT = Path(__file__).resolve().parent / "preset_cache.json"


def main(only=None):
    cache = {}
    if OUT.exists():
        cache = json.loads(OUT.read_text(encoding="utf-8"))
    for p in SCENARIO_PRESETS:
        if only and p["id"] != only:
            continue
        for attempt in range(3):
            try:
                t0 = time.time()
                result = orch.run_full_analysis(p["scenario"])
                cache[p["id"]] = {
                    "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "model": orch.llm.active_model,
                    "result": result,
                }
                print(f"OK  {p['id']:<20} {time.time() - t0:5.1f}s  model={orch.llm.active_model}")
                break
            except Exception as e:  # noqa: BLE001
                print(f"ERR {p['id']} attempt {attempt + 1}: {e}")
                time.sleep(5 * (attempt + 1))
        else:
            print(f"FAILED {p['id']} (kept previous cache entry if any)")
    OUT.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT} with {len(cache)} entries")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)