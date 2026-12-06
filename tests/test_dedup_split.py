import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from kidney_ct.copy_data import CopiedImage
from kidney_ct.dedup import (
    Fingerprint, duplicate_rows, fingerprints, removal_representatives, scan_hamming,
    sensitivity_sweep, stage_counts,
)
from kidney_ct.files import digest
from kidney_ct.split import assign_splits, verify_splits


def test_exact_and_lossless_reencoding_are_removed_but_phash_collision_is_not(tmp_path: Path) -> None:
    samples = []
    for filename in ("normal_00001.png", "normal_00002.png", "normal_00003.bmp", "normal_00004.png"):
        path = tmp_path / filename
        if filename == "normal_00002.png":
            shutil.copy2(tmp_path / "normal_00001.png", path)
        else:
            tone = (5, 5, 5) if filename == "normal_00004.png" else (3, 4, 5)
            Image.new("RGB", (16, 16), tone).save(path)
        samples.append(CopiedImage(filename, "Normal", digest(path), 16, 16, 3, path.suffix))
    records, errors = fingerprints(tmp_path, samples)
    assert not errors
    assert records[0].sha256 == records[1].sha256 != records[2].sha256
    assert records[0].pixel_sha256 == records[2].pixel_sha256 != records[3].pixel_sha256
    # Force an exact pHash collision of distinct pixels to test the tier boundary.
    records[3] = replace(records[3], perceptual=records[0].perceptual)
    assert removal_representatives(records, 0) == [0, 0, 0, 3]
    assert removal_representatives(records, 6) == [0, 0, 0, 3]


def _record(category: str, number: int, phash: int) -> Fingerprint:
    stem = f"{category.lower()}_{number:05d}"
    return Fingerprint(f"images/{category}/{stem}.jpg", category, stem, stem, phash)


def test_transitive_grouping_keeps_distinct_pixels_and_excludes_mixed_labels() -> None:
    records = [
        _record("Normal", 1, 0), _record("Normal", 2, 1), _record("Normal", 3, 3),
        _record("Tumor", 1, 0xff), _record("Stone", 1, 0xfe),
    ]
    representatives = removal_representatives(records, 0)
    pairs = scan_hamming(records, 2)
    table, groups = sensitivity_sweep(records, representatives, pairs, (0, 1, 2), 1)
    assert [(group.members, group.mixed) for group in groups] == [((0, 1, 2), False), ((3, 4), True)]
    assert table[0]["pairs_found"] == 0
    assert table[1]["pairs_found"] == 3
    assert table[1]["groups_formed"] == 2
    assert table[1]["largest_group_size"] == 3
    assert table[1]["mixed_label_groups"] == 1
    rows = assign_splits(records, representatives, groups, (0.70, 0.15, 0.15), 42)
    assert len({row.split for row in rows[:3]}) == 1
    assert all(not row.excluded for row in rows[:3])
    assert all(row.excluded and row.split == "" for row in rows[3:])
    assert stage_counts(records, representatives, groups)["Stone"]["mixed_after_removal"] == 1
    assert [row["exclusion_reason"] for row in duplicate_rows(records, representatives, groups)] == [
        "", "", "", "mixed_label_group", "mixed_label_group",
    ]


def test_split_is_reproducible_disjoint_and_detects_tampering() -> None:
    # Build singleton groups apart from one pair while retaining above-threshold edges.
    records = [_record("Cyst", index + 1, (1 << (index * 2)) | (1 << (index * 2 + 1)))
               for index in range(16)] + [_record("Cyst", 17, 1)]
    representatives = removal_representatives(records, 0)
    pairs = scan_hamming(records, 4)
    _, groups = sensitivity_sweep(records, representatives, pairs, (0, 1, 2, 4), 1)
    rows = assign_splits(records, representatives, groups, (0.70, 0.15, 0.15), 42)
    assert rows == assign_splits(records, representatives, groups, (0.70, 0.15, 0.15), 42)
    assert {row.split for row in rows} == {"train", "val", "test"}
    audit = verify_splits(records, rows, pairs, 1, 42)
    assert audit["groups_crossing_splits"] == audit["cross_split_pairs_at_or_below_threshold"] == 0
    assert audit["split_paths_disjoint"]
    changed = [*rows[:-1], replace(rows[-1], split="val" if rows[0].split == "train" else "train")]
    with pytest.raises(ValueError, match="leakage"):
        verify_splits(records, changed, pairs, 1, 42)
    with pytest.raises(ValueError, match="exactly once"):
        verify_splits(records, [*rows, rows[0]], pairs, 1, 42)
