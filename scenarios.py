from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

_SCENARIOS: Dict[str, dict] = {}
_DEFAULT_ID: str | None = None


def load_scenarios(path: str | None = None) -> None:
    global _SCENARIOS, _DEFAULT_ID
    print(f"[AILA][startup] load_scenarios path={path}", flush=True)
    if path is None:
        path = str(Path(__file__).resolve().parent / "scenarios.json")
    p = Path(path)
    if not p.exists():
        raise RuntimeError(f"Scenario file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RuntimeError("scenarios.json must be a JSON list")
    scenarios: Dict[str, dict] = {}
    for s in data:
        if not isinstance(s, dict):
            continue
        sid = s.get("scenario_id")
        if isinstance(sid, str) and sid.strip():
            scenarios[sid] = s
    if not scenarios:
        raise RuntimeError("No valid scenarios found in scenarios.json")
    _SCENARIOS = scenarios
    _DEFAULT_ID = next(iter(_SCENARIOS.keys()))
    print(f"[AILA][startup] scenarios_loaded count={len(_SCENARIOS)} default={_DEFAULT_ID}", flush=True)


def list_scenarios(include_opening: bool = False) -> List[dict]:
    out: List[dict] = []
    for s in _SCENARIOS.values():
        item = {"scenario_id": s.get("scenario_id"), "title": s.get("title"), "description": s.get("description")}
        if include_opening:
            item["opening_message"] = s.get("opening_message", "")
        out.append(item)
    return out


def get_scenario(scenario_id: str) -> dict:
    if scenario_id in _SCENARIOS:
        return _SCENARIOS[scenario_id]
    if _DEFAULT_ID and _DEFAULT_ID in _SCENARIOS:
        return _SCENARIOS[_DEFAULT_ID]
    return {}
