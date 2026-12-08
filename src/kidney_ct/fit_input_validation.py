"""Fit only on train and validation, then audit the fixed upload gate."""

import argparse
from collections import Counter
import json
import logging
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml

from .annotation_data import read_rows
from .files import digest, staging_file, write_csv
from .inference import Classifier, UploadError, UploadLimits, decode_upload, load_classifier
from .input_validation import inter_channel_difference, neighbor_distances, penultimate_embeddings
from .phase1 import _json
from .preprocessing import app_tensor

LOG = logging.getLogger(__name__)
FIELDS = ("image", "split", "color_difference", "distance", "accepted", "reason")


def collect(root: Path, paths: list[str], split: str, classifier: Classifier,
            limits: UploadLimits) -> tuple[list[dict], np.ndarray]:
    """Preserve file-check failures so reported false rejects include the whole split."""
    records, features, batch = [], [], []
    started = perf_counter()
    for index, relative in enumerate(paths, 1):
        file = (root / relative).resolve()
        if not file.is_relative_to(root.resolve()):
            raise ValueError(f"Image is outside its configured input folder: {relative}.")
        row = dict(image=relative, split=split, color_difference="", distance="", accepted=False, reason="")
        records.append(row)
        try:
            image = decode_upload(file.name, file.read_bytes(), limits)
        except UploadError as error:
            row["reason"] = error.problem.name
        else:
            row["color_difference"] = inter_channel_difference(image)
            batch.append(app_tensor(image, classifier.preprocessing))
        if len(batch) == 32 or (batch and index == len(paths)):
            features.append(penultimate_embeddings(classifier, torch.stack(batch)))
            batch.clear()
        if index % 500 == 0 or index == len(paths):
            LOG.info("%s embeddings: %d/%d images (%.1f seconds)", split, index, len(paths), perf_counter()-started)
    return records, np.concatenate(features) if features else np.zeros((0, 0), dtype=np.float32)


def audit(records: list[dict], features: np.ndarray, bank: np.ndarray, meta: dict) -> list[dict]:
    """Use the frozen configuration to score each eligible image exactly once."""
    decoded = [row for row in records if row["color_difference"] != ""]
    if len(decoded) != len(features):
        raise ValueError("Decoded images and features do not align.")
    distances = neighbor_distances(features, bank, meta["neighbors"]) if decoded else []
    for row, distance in zip(decoded, distances):
        row["distance"] = float(distance)
        row["reason"] = ("COLOR_CONTENT" if row["color_difference"] > meta["color_threshold"] else
                         "DISTRIBUTION" if distance > meta["distance_threshold"] else "")
        row["accepted"] = not row["reason"]
    return records


def _rates(rows: list[dict]) -> dict:
    reasons = Counter(row["reason"] for row in rows if not row["accepted"])
    return {"total": len(rows), "rejected": sum(reasons.values()),
            "rejection_rate": sum(reasons.values()) / len(rows) if rows else None,
            "rejection_reasons": dict(reasons)}


def fit(config: Path) -> None:
    document = yaml.safe_load(config.read_text(encoding="utf-8"))
    workspace = (config.parent / document["paths"]["workspace"]).resolve()
    data = workspace / document["paths"]["project_data"]
    app = document["app"]
    options = app["input_validation"]
    source = data / "metadata/splits.csv"
    bank_file = workspace / options["bank"]
    identifier = {
        "checkpoint_sha256": app["checkpoint_sha256"], "splits_sha256": digest(source),
        "neighbors": options["neighbors"], "train_color_quantile": options["train_color_quantile"],
        "minimum_validation_acceptance": options["minimum_validation_acceptance"],
        "metric": "fifth-neighbor cosine distance" if options["neighbors"] == 5 else "k-th neighbor cosine distance",
        "classifier_preprocessing": app["preprocessing"], "file_checks": app["upload"],
    }
    if (type(options["neighbors"]) is not int or options["neighbors"] < 1
            or not 0 < options["train_color_quantile"] <= 1
            or not 0.98 <= options["minimum_validation_acceptance"] <= 1):
        raise ValueError("Invalid kNN or validation calibration settings.")
    rows = read_rows(source)
    paths = {split: sorted(row["relative_path"] for row in rows if row["split"] == split
                           and row["is_duplicate_excluded"] == "false" and row["exclusion_reason"] == "none")
             for split in ("train", "val", "test")}
    if any(not values or len(values) != len(set(values)) for values in paths.values()):
        raise ValueError("The input-gate split manifest is incomplete or duplicated.")
    if len(set().union(*map(set, paths.values()))) != sum(map(len, paths.values())):
        raise ValueError("The input-gate split manifest overlaps.")
    torch.set_num_threads(app["torch_threads"])
    classifier = load_classifier(workspace, app)
    limits = UploadLimits(**app["upload"])

    if bank_file.is_file():
        if options.get("bank_sha256") and digest(bank_file) != options["bank_sha256"]:
            raise ValueError("The configured input-gate bank checksum differs.")
        with np.load(bank_file, allow_pickle=False) as saved:
            bank = saved["embeddings"]
            metadata = json.loads(saved["metadata"].item())
        if any(metadata.get(key) != value for key, value in identifier.items()):
            raise ValueError("Existing input gate differs from its classifier, split, or calibration configuration.")
        if options.get("color_threshold") not in (None, metadata["color_threshold"]):
            raise ValueError("Existing input gate differs from the configured color threshold.")
        val_rows, val = collect(data, paths["val"], "val", classifier, limits)
    else:
        train_rows, bank = collect(data, paths["train"], "train", classifier, limits)
        valid_train = [row for row in train_rows if row["color_difference"] != ""]
        if len(bank) < options["neighbors"] or len(bank) != len(valid_train):
            raise ValueError("Too few decoded training embeddings for input-gate calibration.")
        quantile = float(np.quantile([row["color_difference"] for row in valid_train],
                                     options["train_color_quantile"], method="higher"))
        color_threshold = min(1.0, quantile + 1 / 255)
        if options.get("color_threshold") not in (None, color_threshold):
            raise ValueError("Configured color threshold differs from the value derived from train.")
        val_rows, val = collect(data, paths["val"], "val", classifier, limits)
        eligible = [row["color_difference"] <= color_threshold for row in val_rows
                    if row["color_difference"] != ""]
        needed = math.ceil(len(val_rows) * options["minimum_validation_acceptance"])
        if sum(eligible) < needed:
            raise ValueError("Too many validation slices failed file/color checks to meet the acceptance target.")
        distances = neighbor_distances(val, bank, options["neighbors"])[eligible]
        threshold = min(2.0, float(np.partition(distances, needed-1)[needed-1]) + 1e-6)
        metadata = {**identifier, "color_threshold": color_threshold, "train_color_quantile_value": quantile,
                    "distance_threshold": threshold, "train_images": len(valid_train), "train_rows": len(train_rows)}
        with staging_file(bank_file) as temporary:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, embeddings=bank,
                                    training_images=np.asarray([row["image"] for row in valid_train]),
                                    metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
            temporary.replace(bank_file)
        LOG.info("Frozen input-gate thresholds before TEST: color=%s distance=%s", color_threshold, threshold)

    result = audit(val_rows, val, bank, metadata)
    val_rates = _rates(result)
    if val_rates["total"] - val_rates["rejected"] < math.ceil(
        val_rates["total"] * options["minimum_validation_acceptance"]
    ):
        raise ValueError("Frozen input gate did not meet its validation acceptance requirement.")
    test_rows, test = collect(data, paths["test"], "test", classifier, limits)
    result.extend(audit(test_rows, test, bank, metadata))
    negatives = data / "ood_negatives"
    negative_paths = sorted(path.relative_to(negatives).as_posix() for path in negatives.rglob("*") if path.is_file())
    negative_rows, negative_features = collect(negatives, negative_paths, "ood_negatives", classifier, limits)
    result.extend(audit(negative_rows, negative_features, bank, metadata))
    report = {**metadata, "bank_sha256": digest(bank_file), "validation": val_rates,
              "test": _rates(test_rows), "ood_negatives": _rates(negative_rows)}
    if negative_rows:
        by_type = {}
        for row in negative_rows:
            parents = Path(row['image']).parts
            kind = parents[0] if len(parents) > 1 else 'unspecified'
            by_type.setdefault(kind, []).append(row)
        report['ood_negatives_by_type'] = {kind: _rates(rows) for kind, rows in sorted(by_type.items())}
    directory = bank_file.parent
    result_file = directory / "input_validation_predictions.csv"
    canonical = [{key: str(value) for key, value in row.items()} for row in result]
    if not result_file.exists() or read_rows(result_file) != canonical:
        write_csv(result_file, FIELDS, result)
    report_file = directory / "input_validation_report.json"
    if not report_file.exists() or json.loads(report_file.read_text(encoding="utf-8")) != report:
        _json(report_file, report)
    LOG.info("Input gate audit: %s", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    logging.basicConfig(level=logging.INFO)
    fit(parser.parse_args().config.resolve())
