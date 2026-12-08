"""Keep development artifacts out of production model and report consumers."""

import json
from pathlib import Path


def refuse_partial(path: Path, payload: dict | None = None) -> None:
    parts = (*path.parts, *path.resolve().parts)
    if (any(part.casefold() == "dev_runs" or part.upper().startswith("PARTIAL_") for part in parts)
            or (payload is not None and (payload.get("partial") or payload.get("dataset") == "PARTIAL"))):
        raise ValueError(f"PARTIAL segmentation artifacts are for development only: {path}")


def load_final_report(path: Path) -> dict:
    """Allow only final segmentation metrics in report and dashboard consumers."""
    refuse_partial(path)
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    refuse_partial(path, payload)
    if payload.get("dataset") != "real":
        raise ValueError(f"Expected a real final segmentation report: {path}")
    return payload
