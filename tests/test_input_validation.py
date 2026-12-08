"""Check the upload gate without including synthetic images in the audit report."""

from pathlib import Path
import random

import numpy as np
from PIL import Image
import pytest
import torch
import yaml

from kidney_ct.annotation_data import read_rows
from kidney_ct.inference import UploadError, UploadLimits, UploadProblem, decode_upload, load_classifier
from kidney_ct.input_validation import inter_channel_difference, load_input_validator, neighbor_distances, validate_input

ROOT = Path(__file__).resolve().parents[1]


def test_inter_channel_difference_and_known_knn_distance():
    gray = Image.new("RGB", (256, 200), (17, 17, 17))
    color = Image.new("RGB", (256, 200), (255, 0, 0))
    assert inter_channel_difference(gray) == 0
    assert inter_channel_difference(color) == pytest.approx(2 / 3)
    vectors = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    assert neighbor_distances(vectors[:1], vectors, 2).tolist() == [1]


@pytest.fixture(scope="module")
def configured_gate():
    config = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    app = config["app"]
    bank = app["input_validation"]
    if not bank["bank_sha256"] or not (ROOT / bank["bank"]).is_file():
        pytest.skip("The real-classifier integration tests require the locally calibrated embedding bank.")
    torch.set_num_threads(app["torch_threads"])
    return (load_classifier(ROOT, app), load_input_validator(ROOT, app),
            UploadLimits(**app["upload"]), ROOT / config["paths"]["project_data"])


def test_synthetic_color_and_grayscale_noise_are_rejected(configured_gate):
    classifier, validator, _, _ = configured_gate
    color = Image.new("RGB", (256, 256), (60, 145, 240))
    with pytest.raises(UploadError) as color_error:
        validate_input(color, classifier, validator)
    assert color_error.value.problem == UploadProblem.COLOR_CONTENT
    pixels = np.random.default_rng(42).integers(0, 256, (512, 512), dtype=np.uint8)
    with pytest.raises(UploadError) as noise_error:
        validate_input(Image.fromarray(pixels), classifier, validator)
    assert noise_error.value.problem == UploadProblem.DISTRIBUTION


def test_live_gate_matches_frozen_audit_for_seeded_held_out_ct(configured_gate):
    classifier, validator, limits, data = configured_gate
    audit_file = ROOT / "outputs/input_validation/input_validation_predictions.csv"
    if not audit_file.is_file():
        pytest.skip("The held-out audit has not been generated.")
    audited = {row["image"]: row for row in read_rows(audit_file) if row["split"] == "test"}
    rows = read_rows(data / "metadata/splits.csv")
    test_images = sorted(row["relative_path"] for row in rows if row["split"] == "test"
                         and row["is_duplicate_excluded"] == "false" and row["exclusion_reason"] == "none")
    accepted = 0
    for relative in random.Random(42).sample(test_images, 12):
        image = data / relative
        try:
            validate_input(decode_upload(image.name, image.read_bytes(), limits), classifier, validator)
        except UploadError as error:
            assert audited[relative]["accepted"] == "False"
            assert audited[relative]["reason"] == error.problem.name
        else:
            assert audited[relative]["accepted"] == "True"
            accepted += 1
    assert accepted > 0
