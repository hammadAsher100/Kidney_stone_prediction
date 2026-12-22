from __future__ import annotations

import numpy as np
import pytest

from yolo_seg.kssd_phase1 import binarize_kssd_mask, decoded_pixel_hash, read_kssd_mask, score_binary


def test_kssd_raster_threshold_preserves_low_tiny_region() -> None:
    raw = np.array([[0, 127], [128, 255]], dtype=np.uint8)
    assert binarize_kssd_mask(raw).tolist() == [[False, False], [True, True]]


def test_kssd_mask_reader_refuses_test_before_archive_read() -> None:
    class ArchiveSpy:
        called = False

        def read(self, _name: str) -> bytes:
            self.called = True
            raise AssertionError("test mask archive member must not be read")

    archive = ArchiveSpy()
    with pytest.raises(PermissionError, match="forbidden"):
        read_kssd_mask(archive, "data/label/sealed.tif", "test")  # type: ignore[arg-type]
    assert not archive.called


def test_score_binary_reports_small_region_exactly() -> None:
    truth = np.zeros((4, 4), dtype=bool)
    truth[1, 1] = True
    prediction = truth.copy()
    prediction[1, 2] = True
    metrics = score_binary(truth, prediction)
    assert metrics["dice"] == pytest.approx(2 / 3)
    assert metrics["iou"] == pytest.approx(1 / 2)
    assert metrics["precision"] == pytest.approx(1 / 2)
    assert metrics["sensitivity"] == pytest.approx(1)
    assert metrics["truth_pixels"] == 1
    assert metrics["detected"] == 1


def test_detection_requires_overlap_not_any_foreground() -> None:
    truth = np.zeros((8, 8), dtype=bool)
    prediction = np.zeros_like(truth)
    truth[1, 1] = True
    prediction[6, 6] = True
    assert score_binary(truth, prediction)["detected"] == 0


def test_decoded_pixel_hash_ignores_lossless_encoding() -> None:
    from io import BytesIO
    from PIL import Image

    image = Image.fromarray(np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3), "RGB")
    encoded: list[bytes] = []
    for format_name in ("PNG", "BMP"):
        stream = BytesIO()
        image.save(stream, format=format_name)
        encoded.append(stream.getvalue())
    assert decoded_pixel_hash(encoded[0]) == decoded_pixel_hash(encoded[1])
