import io
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kidney_ct.config import CLASSES
from kidney_ct.pair_similarity import PAIR_DTYPE, exhaustive_pairs
from kidney_ct.pixel_data import DescriptorData, PixelSettings, WorkingImage, pixel_descriptor
from kidney_ct.pixel_split import (
    PixelGroups, assign_pixel_splits, label_conflicts, similarity_groups, split_rows,
)


@pytest.fixture
def settings() -> PixelSettings:
    return PixelSettings.load(Path(__file__).resolve().parents[1] / "configs" / "config.yaml")


def _image() -> Image.Image:
    y, x = np.mgrid[-64:64, -80:80]
    body = (x / 65) ** 2 + (y / 53) ** 2 < 1
    tissue = 100 + 40 * np.sin(x / 8) * np.cos(y / 11) + (x // 6) + (y // 9)
    return Image.fromarray(np.where(body, tissue, 0).astype(np.uint8))


def _describe(image: Image.Image, settings: PixelSettings) -> np.ndarray:
    return pixel_descriptor(image, settings.size, settings.body_threshold, settings.min_body_fraction)


def _jpeg(image: Image.Image, quality: int) -> Image.Image:
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG", quality=quality)
    encoded.seek(0)
    with Image.open(encoded) as decoded:
        return decoded.copy()


def test_descriptor_is_deterministic_and_self_ncc_is_one(settings: PixelSettings) -> None:
    image = _image()
    first, second = _describe(image, settings), _describe(image, settings)
    np.testing.assert_array_equal(first, second)
    assert first.dtype == np.float32
    assert first.mean() == pytest.approx(0, abs=1e-7)
    assert float(first @ second) == pytest.approx(1, abs=1e-6)


def test_jpeg_reencode_exceeds_group_threshold(settings: PixelSettings) -> None:
    first = _jpeg(_image(), 90)
    second = _jpeg(first, 72)
    assert float(_describe(first, settings) @ _describe(second, settings)) > settings.ncc_group


def test_average_linkage_caps_similarity_chain_and_preserves_split_constraint(
    settings: PixelSettings,
) -> None:
    step = 0.75 * math.acos(settings.ncc_group)
    matrix = np.asarray([[math.cos(index * step), math.sin(index * step)] for index in range(3)],
                        dtype=np.float32)
    pairs = np.array([(first, second, matrix[first] @ matrix[second], 0, True, True)
                      for first, second in ((0, 1), (0, 2), (1, 2))], dtype=PAIR_DTYPE)
    assert pairs[0]["ncc"] > settings.ncc_group and pairs[2]["ncc"] > settings.ncc_group
    assert pairs[1]["ncc"] < settings.ncc_group
    groups = similarity_groups(matrix, pairs, np.ones(3, dtype=bool), settings.ncc_group, 2, 1)
    assert groups.allocation_components == ((0, 1, 2),)
    assert groups.oversized_components == 1
    assert groups.refined_edge_count == 1
    assert sorted(map(len, groups.groups)) == [1, 2]


def test_cross_label_conflicts_exclude_only_qualifying_endpoints(settings: PixelSettings) -> None:
    pairs = np.array([(0, 1, 1, 0, False, True),
                      (2, 3, settings.ncc_conflict - 0.01, 0, False, True),
                      (4, 5, 1, 0, True, True)], dtype=PAIR_DTYPE)
    conflicts, excluded = label_conflicts(pairs, settings.ncc_conflict)
    assert conflicts["first"].tolist() == [0]
    assert excluded == {0, 1}


def _record(category: str, index: int) -> WorkingImage:
    stem = f"{category.lower()}_{index + 1:05d}"
    return WorkingImage(f"images/{category}/{stem}.jpg", category, stem, 100, 100)


def test_split_holds_refined_groups_and_connected_components(settings: PixelSettings) -> None:
    records = [_record(category, index) for category in CLASSES for index in range(20)]
    singletons = tuple((index,) for index in range(3, len(records)))
    groups = PixelGroups(((0, 1), (2,), *singletons), ((0, 1, 2), *singletons), 1, 1)
    allocations, _ = assign_pixel_splits(records, groups, settings.split_ratios, settings.seed)
    rows = split_rows(records, list(range(len(records))), set(), groups, allocations)
    assert allocations[0] == allocations[1] == allocations[2]
    by_split = [{row["relative_path"] for row in rows if row["split"] == split}
                for split in ("train", "val", "test")]
    assert sum(map(len, by_split)) == len(set.union(*by_split)) == len(records)
    for group in {row["group_id"] for row in rows}:
        assert len({row["split"] for row in rows if row["group_id"] == group}) == 1


def test_exhaustive_similarity_includes_pairs_beyond_hamming_bands(settings: PixelSettings) -> None:
    records = [_record("Normal", 0), _record("Normal", 1), _record("Stone", 0)]
    descriptors = DescriptorData(
        np.array([[1, 0], [1, 0], [1, 0]], dtype=np.float32),
        np.array([0, 0, 2**64 - 1], dtype=np.uint64), False, 0, 0, "",
    )
    audit = exhaustive_pairs(descriptors, records, settings)
    assert audit.all_pairs == len(audit.pairs) == 3
    assert audit.pairs["hamming"].tolist() == [0, 64, 64]
    assert sum(row["pairs"] for row in audit.evidence) == 1


def test_export_floor_does_not_round_down_to_a_lower_float32_score(settings: PixelSettings) -> None:
    records = [_record("Normal", 0), _record("Normal", 1)]
    score = np.float32(0.90)
    assert float(score) < 0.90
    matrix = np.array([[1, 0], [score, math.sqrt(1 - float(score)**2)]], dtype=np.float32)
    descriptors = DescriptorData(matrix, np.zeros(2, dtype=np.uint64), False, 0, 0, "")
    audit = exhaustive_pairs(descriptors, records, replace(settings, pair_floor=0.90))
    assert audit.all_pairs == 1 and not audit.pairs.size
    assert audit.samples.counts[3, True] == 0
