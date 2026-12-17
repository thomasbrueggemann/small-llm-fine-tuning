"""Automatic scoring on the held-out test set.

"Does it look better?" is not an evaluation. Each dataset declares a scorer in
its task.json, and every run is measured the same way:

  json_fields  valid JSON?  each field correct?  every field correct?
  exact        the answer equals the expected label
"""

from __future__ import annotations

import json
import re
from pathlib import Path

def load_task(data_dir: Path) -> dict:
    path = Path(data_dir) / "task.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"scorer": "exact"}


def parse_json(text: str):
    """Lenient: accept ```json fences or text around the object, as a downstream parser might."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
    return None


def _norm(v):
    if isinstance(v, str):
        return v.strip().lower()
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def score_json_fields(outputs: list[str], expected: list[str]) -> dict:
    """Field-by-field comparison. The fields come from the expected answers, so any JSON task works."""
    wanted = [json.loads(e) for e in expected]
    fields: list[str] = []
    for w in wanted:  # keep first-seen order (for bookings: the schema order)
        fields += [k for k in w if k not in fields]
    valid, all_right = 0, 0
    per_field = {f: 0 for f in fields}
    for out, want in zip(outputs, wanted):
        got = parse_json(out)
        if not isinstance(got, dict):
            continue
        valid += 1
        right = [f for f in fields if f in want and f in got and _norm(got[f]) == _norm(want[f])]
        right += [f for f in fields if f not in want and f not in got]  # correctly left out
        for f in right:
            per_field[f] += 1
        all_right += len(right) == len(fields)
    n = len(outputs)
    return {
        "valid JSON": valid / n,
        "fields correct": sum(per_field.values()) / (n * len(fields)),
        "all fields correct": all_right / n,
        **{f"  {f}": per_field[f] / n for f in fields},
    }


def score_exact(outputs: list[str], expected: list[str]) -> dict:
    hits = sum(o.strip().strip(".").lower() == e.strip().lower() for o, e in zip(outputs, expected))
    return {"accuracy": hits / len(outputs)}


def score(task: dict, outputs: list[str], expected: list[str], prompts: list[list[dict]]) -> dict:
    kind = task.get("scorer", "exact")
    if kind == "json_fields":
        return score_json_fields(outputs, expected)
    return score_exact(outputs, expected)


def fmt(value: float, key: str) -> str:
    return f"{value:.0f}" if key.startswith("avg") else f"{100 * value:.0f}%"
