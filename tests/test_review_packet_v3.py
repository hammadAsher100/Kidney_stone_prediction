from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import pytest

from scripts import review_packet_v3 as packet


def fixture_packet(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(packet, "OUT", tmp_path)
    records = [
        {"image": "images/Cyst/cyst_a.jpg", "group": "group_a", "width": 10, "height": 12,
         "sha256": "a" * 64, "split": "train", "role": "development"},
        {"image": "images/Cyst/cyst_b.jpg", "group": "group_b", "width": 10, "height": 12,
         "sha256": "b" * 64, "split": "train", "role": "reserved"},
    ]
    (tmp_path / "packet_key.json").write_text(json.dumps(records), encoding="utf-8")
    cases = {f"R{i:03d}": {"width": r["width"], "height": r["height"], "sha256": r["sha256"],
                            "status": "pending", "ambiguous": False, "notes": "", "lesions": []}
             for i, r in enumerate(records, 1)}
    obj = {"schema": packet.SCHEMA, "packet": packet.packet_key(records), "final": True,
           "reviewer": "reviewer-123", "role": "external reviewer", "date": date.today().isoformat(),
           "independent": True, "cases": cases}
    path = tmp_path / "review.json"
    path.write_text(json.dumps(obj), encoding="utf-8")
    return records, obj, path


def test_import_splits_by_frozen_role_and_preserves_review_provenance(tmp_path, monkeypatch):
    _, obj, path = fixture_packet(tmp_path, monkeypatch)
    obj["cases"]["R001"].update(status="absent")
    path.write_text(json.dumps(obj), encoding="utf-8")
    destination = packet.ingest(path, "v1")
    development = json.loads((destination / "development/annotations.json").read_text())
    reserved = json.loads((destination / "reserved/annotations.json").read_text())
    assert list(development["responses"]) == ["R001"]
    assert reserved["responses"] == {}
    assert development["verification"] == "submitted_not_credential_verified"
    assert development["reviewer"] == "reviewer-123"
    assert development["responses"]["R001"]["status"] == "absent"
    with pytest.raises(FileExistsError):
        packet.ingest(path, "v1")


@pytest.mark.parametrize("edit", [
    {"packet": "wrong"}, {"independent": False}, {"final": False}, {"reviewer": ""},
])
def test_rejects_invalid_packet_before_publishing(tmp_path, monkeypatch, edit):
    _, obj, path = fixture_packet(tmp_path, monkeypatch)
    path.write_text(json.dumps(obj | edit), encoding="utf-8")
    with pytest.raises(ValueError):
        packet.ingest(path, "v1")
    assert not (tmp_path / "releases/v1").exists()


def test_rejects_changed_image_identity(tmp_path, monkeypatch):
    _, obj, path = fixture_packet(tmp_path, monkeypatch)
    obj["cases"]["R001"].update(status="absent", sha256="0" * 64)
    path.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        packet.ingest(path, "v1")
    assert not (tmp_path / "releases/v1").exists()
