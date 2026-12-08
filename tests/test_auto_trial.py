"""Exercise isolated automatic proposal and review records with local fixtures."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from kidney_ct.annotation_data import read_rows
from kidney_ct.auto_trial import (
    RESULT_COLUMNS, VERDICT_COLUMNS, prepare_auto_trial, record_trial_reviews, review_sheet, run_trial, trial_root,
)
from kidney_ct.files import digest, write_csv
from test_annotation_workflow import cohort

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def test_review_sheet_preserves_exact_stem_order_over_twenty_panels(tmp_path) -> None:
    overlay = tmp_path / "overlay.png"
    Image.new("RGB", (18, 15), "blue").save(overlay)
    stems = [f"stone_{i:05d}" for i in range(21, 0, -1)]
    rows = [{**dict.fromkeys(RESULT_COLUMNS, ""), "stem": stem, "class": "Stone", "method": "M3",
             "target": "Stone", "overlay": overlay.name, "status": "ai_proposed"} for stem in stems]
    write_csv(tmp_path / "trial_log.csv", RESULT_COLUMNS, rows)
    template = review_sheet(tmp_path, stems, "M3", "Stone")
    assert [row["stem"] for row in read_rows(template)] == stems
    for page, expected in enumerate((stems[:20], stems[20:]), 1):
        with Image.open(template.parent / f"sheet_{page:02d}.png") as image:
            assert json.loads(image.info["trial_stems"]) == expected
    before = {path: (digest(path), path.stat().st_mtime_ns) for path in template.parent.iterdir()}
    assert review_sheet(tmp_path, stems, "M3", "Stone") == template
    assert before == {path: (digest(path), path.stat().st_mtime_ns) for path in template.parent.iterdir()}


def test_trial_rerun_and_nonexpert_verdict_leave_approval_ledger_unchanged(cohort) -> None:
    settings, _, references = cohort
    selected = prepare_auto_trial(settings, count=1)
    assert Counter(item.category for item in selected) == {"Cyst": 1, "Tumor": 1, "Stone": 1}
    assert all(item.split == "train" and item not in references for item in selected)
    approval_ledger = settings.metadata / "annotation_log.csv"
    approval_before = digest(approval_ledger)
    for item in selected:
        pixels = np.full((item.height, item.width), 120, dtype=np.uint8)
        pixels[12:18, 15:22] = 250
        pixels[7:12, 8:13] = 10
        Image.fromarray(pixels).save(settings.data / item.image, format="PNG")
    text_calls = []

    def text_mask(rgb, prompt):
        text_calls.append(prompt)
        result = np.zeros(rgb.shape[:2], dtype=np.float32)
        result[4:24, 4:30] = .9
        return result

    class BoxFixture:
        def masks(self, rgb, boxes):
            masks = []
            for x0, y0, x1, y1 in boxes:
                mask = np.zeros(rgb.shape[:2], dtype=bool)
                mask[int(y0):int(y1) + 1, int(x0):int(x1) + 1] = True
                masks.append(mask)
            return masks

    options = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["auto_trial"]
    options["cyst_percentile"] = 1
    run_trial(settings, text_mask, BoxFixture(), "fixture", set(options["published_ct_prompts"]), options, count=1)
    assert text_calls == ["kidney", "kidney cyst", "kidney tumor"] * 3
    root = trial_root(settings)
    results = read_rows(root / "trial_log.csv")
    assert len(results) == 18
    assert not any(row["method"] == "M1" and row["target"] == "Stone" for row in results)
    assert {row["status"] for row in results if row["method"] in ("M2", "M3")} == {"ai_proposed"}
    stem = Path(selected[0].image).stem
    template = review_sheet(root, [stem], "M1", "Cyst")
    write_csv(template, VERDICT_COLUMNS, [{"stem": stem, "verdict": "ok", "reviewer": "Fixture",
                                          "note": "Visible outline", "date": "2026-12-07"}])
    assert record_trial_reviews(root, template) == 1
    event, = read_rows(root / "visual_reviews.csv")
    assert (event["status"], event["reviewer"], event["review_note"]) == (
        "visually_reviewed", "Fixture", "non-expert visual review")
    assert digest(approval_ledger) == approval_before
    assert all(row["status"] != "approved" for row in read_rows(root / "trial_log.csv"))
    before = {path: (digest(path), path.stat().st_mtime_ns) for path in root.rglob("*") if path.is_file()}
    assert record_trial_reviews(root, template) == 0
    run_trial(settings, text_mask, BoxFixture(), "fixture", set(options["published_ct_prompts"]), options, count=1)
    assert before == {path: (digest(path), path.stat().st_mtime_ns) for path in root.rglob("*") if path.is_file()}
