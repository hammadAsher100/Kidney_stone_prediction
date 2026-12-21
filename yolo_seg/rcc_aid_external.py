"""Build a patient-separated RCC-AID external cohort without downloading unrelated scans.

The RCC-AID archive is a 4.1 GB ZIP containing NIfTI volumes. This utility uses
HTTP byte ranges to retrieve only scans whose masks contain a cyst, retaining
the paired tumor labels and keeping all phases from one patient in one split.
It writes source volumes and a provenance manifest; it does not alter project_data
or automatically promote external data into the deployed training cohort.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import tempfile
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import BinaryIO

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


RECORD = "https://zenodo.org/records/20719257"
API = "https://zenodo.org/api/records/20719257"
IMAGE_KEY = "images.zip"
LABEL_KEY = "labels.zip"
METADATA_KEY = "metadata.csv"
BLOCK_SIZE = 4 * 1024 * 1024
LABELS = {0: "background", 1: "kidney", 2: "mass", 3: "cyst"}


def resilient_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=5, connect=5, read=5, status=5, backoff_factor=1.5,
                  status_forcelist=(429, 500, 502, 503, 504), allowed_methods={"GET"})
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HTTPRangeReader(io.RawIOBase):
    """Seekable read-only HTTP object for ZIP central-directory range access."""

    def __init__(self, url: str, size: int) -> None:
        super().__init__()
        self.url, self.size, self.position = url, size, 0
        self.cache: dict[int, bytes] = {}
        self.session = resilient_session()
        self.lock = threading.Lock()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self.position + offset
        elif whence == io.SEEK_END:
            target = self.size + offset
        else:
            raise ValueError(f"Invalid seek mode: {whence}")
        if target < 0:
            raise ValueError("Negative seek")
        self.position = target
        return target

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self.position
        size = min(size, max(0, self.size - self.position))
        pieces: list[bytes] = []
        while size:
            start = self.position // BLOCK_SIZE * BLOCK_SIZE
            end = min(self.size, start + BLOCK_SIZE) - 1
            with self.lock:
                data = self.cache.get(start)
                if data is None:
                    response = self.session.get(
                        self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=(30, 120)
                    )
                    response.raise_for_status()
                    if response.status_code != 206:
                        raise OSError("RCC-AID server ignored an HTTP range request")
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {start}-"):
                        raise OSError(f"Unexpected HTTP Content-Range: {content_range}")
                    data = response.content
                    self.cache = {start: data}
            offset = self.position - start
            take = min(size, len(data) - offset)
            if take < 1:
                raise OSError("Empty RCC-AID byte-range response")
            pieces.append(data[offset:offset + take])
            self.position += take
            size -= take
        return b"".join(pieces)


def api_files() -> dict[str, dict]:
    response = resilient_session().get(API, timeout=(30, 120))
    response.raise_for_status()
    record = response.json()
    if record.get("doi") != "10.5281/zenodo.20719257":
        raise ValueError("Zenodo returned an unexpected RCC-AID record")
    return {item["key"]: item for item in record["files"]}


def image_member_from_mask(mask_name: str) -> str:
    if not mask_name.startswith("labels/"):
        raise ValueError(f"Unexpected RCC-AID mask path: {mask_name}")
    filename = Path(mask_name).name
    if not filename.endswith("_seg.nii.gz"):
        raise ValueError(f"Unexpected RCC-AID mask path: {mask_name}")
    return "images/" + filename.removeprefix("labels/").removesuffix("_seg.nii.gz") + ".nii.gz"


def deterministic_split(patients: pd.DataFrame, seed: int) -> dict[str, str]:
    """Hold out 20% of cyst-positive patients within each TCGA collection."""
    split: dict[str, str] = {}
    for collection, rows in patients.groupby("Collection", sort=True):
        ids = sorted(rows["PatientID"].astype(str).unique())
        random.Random(seed + sum(map(ord, str(collection)))).shuffle(ids)
        n_val = max(1, round(len(ids) * 0.20))
        if len(ids) - n_val < 1:
            raise ValueError(f"Collection {collection} needs at least two patients")
        for patient in ids[:n_val]:
            split[patient] = "external_validation"
        for patient in ids[n_val:]:
            split[patient] = "train"
    return split


def inventory_masks(labels_zip: Path, metadata: pd.DataFrame) -> list[dict[str, str]]:
    """Inspect all small label volumes and retain only cyst-positive scan pairs."""
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Install nibabel and numpy in the local environment first") from exc
    indexed = metadata.set_index("SeriesInstanceUID", drop=False)
    cached = labels_zip.parent / "scan_inventory.csv"
    rows: list[dict[str, str]] = []
    if cached.is_file():
        inventory = pd.read_csv(cached)
        if not {"file", "patient", "collection", "phase", "cyst", "shape", "mask_sha"}.issubset(inventory.columns):
            raise ValueError("Cached RCC-AID mask inventory schema mismatch")
        for item in inventory.to_dict("records"):
            mask_path = labels_zip.parent / "labels" / str(item["file"])
            if not mask_path.is_file() or sha256(mask_path) != str(item["mask_sha"]):
                raise ValueError(f"Cached RCC-AID mask inventory hash mismatch: {mask_path.name}")
            member = "labels/" + str(item["file"])
            uid = Path(member).name.split("_acq_", 1)[0].split("_", 1)[1].replace("_", ".")
            if uid not in indexed.index:
                raise ValueError(f"No RCC-AID metadata row for series {uid}")
            source = indexed.loc[uid]
            rows.append({
                "patient_id": str(source["PatientID"]), "collection": str(source["Collection"]),
                "phase": str(source["phase_name"]), "series_instance_uid": uid,
                "image_member": image_member_from_mask(member), "mask_member": member,
                "shape": str(item["shape"]), "mass_present": str(bool(item["tumor"])).lower(),
                "cyst_present": str(bool(item["cyst"])).lower(),
            })
        return sorted(rows, key=lambda r: (r["patient_id"], r["series_instance_uid"]))
    extracted_labels = labels_zip.parent / "labels"
    with tempfile.TemporaryDirectory(prefix="rcc_aid_mask_scan_") as temporary:
      with zipfile.ZipFile(labels_zip) as archive:
        for member in archive.namelist():
            if not member.endswith("_seg.nii.gz"):
                continue
            image_member = image_member_from_mask(member)
            uid = Path(member).name.split("_acq_", 1)[0].split("_", 1)[1].replace("_", ".")
            if uid not in indexed.index:
                raise ValueError(f"No RCC-AID metadata row for series {uid}")
            row = indexed.loc[uid]
            mask_path = extracted_labels / Path(member).name
            if not mask_path.is_file():
                mask_path = Path(temporary) / Path(member).name
                with archive.open(member) as source, mask_path.open("wb") as target:
                    shutil.copyfileobj(source, target, 1024 * 1024)
            data = nib.load(str(mask_path), keep_file_open=False)
            mask = np.asanyarray(data.dataobj)
            rounded = np.rint(mask)
            if (not np.isfinite(mask).all() or np.max(np.abs(mask - rounded)) > 1e-4 or
                    not set(np.unique(rounded).astype(int).tolist()).issubset(LABELS)):
                raise ValueError(f"Unexpected RCC-AID mask values in {member}")
            cyst_pixels = int(np.count_nonzero(rounded == 3))
            rows.append({
                "patient_id": str(row["PatientID"]),
                "collection": str(row["Collection"]),
                "phase": str(row["phase_name"]),
                "series_instance_uid": uid,
                "image_member": image_member,
                "mask_member": member,
                "shape": "x".join(map(str, data.shape)),
                "mass_present": str(bool(np.count_nonzero(rounded == 2))).lower(),
                "cyst_present": str(bool(cyst_pixels)).lower(),
            })
    return sorted(rows, key=lambda r: (r["patient_id"], r["series_instance_uid"]))


def plan(labels_zip: Path, metadata_path: Path, seed: int) -> list[dict[str, str]]:
    metadata = pd.read_csv(metadata_path, dtype=str)
    required = {"PatientID", "Collection", "SeriesInstanceUID", "phase_name"}
    if not required.issubset(metadata.columns):
        raise ValueError("RCC-AID metadata schema mismatch")
    all_scans = inventory_masks(labels_zip, metadata)
    cyst_patients = {row["patient_id"] for row in all_scans if row["cyst_present"] == "true"}
    scans = [row for row in all_scans if row["patient_id"] in cyst_patients]
    patient_rows = pd.DataFrame(scans).merge(
        metadata[["PatientID", "Collection"]].drop_duplicates(),
        left_on=["patient_id", "collection"], right_on=["PatientID", "Collection"], how="left"
    )
    patient_split = deterministic_split(patient_rows, seed)
    for row in scans:
        row["split"] = patient_split[row["patient_id"]]
        row["image_path"] = f"images/{row['patient_id']}/{Path(row['image_member']).name}"
        row["mask_path"] = f"masks/{row['patient_id']}/{Path(row['mask_member']).name}"
        row["source"] = "RCC-AID v2; model-initialized, human-corrected external annotation"
        row["source_doi"] = "10.5281/zenodo.20719257"
        row["label_mapping"] = "RCC-AID 2=mass->Tumor, 3=cyst->Cyst; kidney label 1 excluded"
    return scans


def download_member(url: str, size: int, member: str, destination: Path) -> dict[str, str | int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    with zipfile.ZipFile(HTTPRangeReader(url, size)) as archive:
        info = archive.getinfo(member)
        if destination.is_file():
            crc, file_size = 0, 0
            with destination.open("rb") as existing:
                for chunk in iter(lambda: existing.read(4 * 1024 * 1024), b""):
                    crc = zlib.crc32(chunk, crc)
                    file_size += len(chunk)
            if file_size == info.file_size and (crc & 0xFFFFFFFF) == info.CRC:
                return {"bytes": file_size, "sha256": sha256(destination),
                        "zip_crc32": f"{info.CRC:08x}"}
            destination.unlink()
    if partial.exists():
        partial.unlink()
    with zipfile.ZipFile(HTTPRangeReader(url, size)) as archive:
        info = archive.getinfo(member)
        with archive.open(info) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target, 4 * 1024 * 1024)
    if partial.stat().st_size != info.file_size:
        partial.unlink(missing_ok=True)
        raise OSError(f"Size mismatch extracting {member}")
    partial.replace(destination)
    return {"bytes": info.file_size, "sha256": sha256(destination), "zip_crc32": f"{info.CRC:08x}"}


def export_slices(rows: list[dict[str, str]], output: Path, *, input_root: Path | None = None) -> dict[str, dict[str, int]]:
    """Export kidney-containing axial slices with project-compatible class IDs.

    RCC-AID values are 0 background, 1 kidney, 2 mass, 3 cyst. The project
    segmentation IDs are 0 background, 1 Cyst, 2 Tumor, 3 Stone. Kidney pixels
    are intentionally mapped to background; external Stone supervision is absent.
    """
    try:
        import nibabel as nib
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Install nibabel, numpy, and Pillow to export 2D slices") from exc
    manifest_rows = []
    input_root = (input_root or output).resolve()
    output = output.resolve()
    counts = {split: {"slices": 0, "cyst_positive": 0, "tumor_positive": 0,
                      "cyst_pixels": 0, "tumor_pixels": 0}
              for split in ("train", "external_validation")}
    for scan_index, row in enumerate(rows, 1):
        image_path = input_root / row["image_path"]
        mask_path = input_root / row["mask_path"]
        image_nii = nib.as_closest_canonical(nib.load(str(image_path)))
        mask_nii = nib.as_closest_canonical(nib.load(str(mask_path)))
        if image_nii.shape != mask_nii.shape or not np.allclose(
                image_nii.affine, mask_nii.affine, atol=1e-4, rtol=1e-5):
            raise ValueError(f"Canonical image/mask geometry mismatch: {row['series_instance_uid']}")
        volume = image_nii.get_fdata(dtype=np.float32)
        source_mask = np.rint(np.asanyarray(mask_nii.dataobj)).astype(np.uint8)
        if volume.shape != source_mask.shape:
            raise ValueError(f"Canonical array shape mismatch: {row['series_instance_uid']}")
        if not np.isfinite(volume).all():
            raise ValueError(f"Non-finite CT values: {row['series_instance_uid']}")
        target = np.zeros(source_mask.shape, dtype=np.uint8)
        target[source_mask == 3] = 1
        target[source_mask == 2] = 2
        # Keep slices where the kidney was annotated, including class-specific
        # negative slices within the same patient and acquisition phase.
        covered = (source_mask > 0).any(axis=(0, 1))
        basename = Path(row["image_member"]).stem.removesuffix(".nii")
        for z in np.flatnonzero(covered):
            # Canonical NIfTI voxel axes are R, A, S. Render axial slices with
            # anterior at the top and patient right at display-left, matching
            # conventional radiological CT. Apply the identical map to labels.
            pixels = target[::-1, ::-1, z].T
            ct = volume[::-1, ::-1, z].T
            gray = np.rint(np.clip((ct + 200.0) / 500.0, 0.0, 1.0) * 255.0).astype(np.uint8)
            name = "{}_{}_z{:04d}.png".format(row["patient_id"], basename, int(z))
            image_rel = "slices/{}/images/{}".format(row["split"], name)
            mask_rel = "slices/{}/masks/{}".format(row["split"], name)
            image_out, mask_out = output / image_rel, output / mask_rel
            image_out.parent.mkdir(parents=True, exist_ok=True)
            mask_out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(gray, mode="L").save(image_out, format="PNG", optimize=True)
            Image.fromarray(pixels, mode="L").save(mask_out, format="PNG", optimize=True)
            cyst_count = int(np.count_nonzero(pixels == 1))
            tumor_count = int(np.count_nonzero(pixels == 2))
            counts[row["split"]]["slices"] += 1
            counts[row["split"]]["cyst_positive"] += int(cyst_count > 0)
            counts[row["split"]]["tumor_positive"] += int(tumor_count > 0)
            counts[row["split"]]["cyst_pixels"] += cyst_count
            counts[row["split"]]["tumor_pixels"] += tumor_count
            manifest_rows.append({
                "patient_id": row["patient_id"], "collection": row["collection"],
                "phase": row["phase"], "series_instance_uid": row["series_instance_uid"],
                "slice_index_ras_superior": int(z), "split": row["split"],
                "image": image_rel, "mask": mask_rel,
                "source_image_nii": str(image_path), "source_mask_nii": str(mask_path),
                "source_image_sha256": sha256(image_path), "source_mask_sha256": sha256(mask_path),
                "image_sha256": sha256(image_out), "mask_sha256": sha256(mask_out),
                "image_pixels_sha256": hashlib.sha256(
                    "L:{}:{}:".format(gray.shape[1], gray.shape[0]).encode() + gray.tobytes()).hexdigest(),
                "mask_pixels_sha256": hashlib.sha256(
                    "L:{}:{}:".format(pixels.shape[1], pixels.shape[0]).encode() + pixels.tobytes()).hexdigest(),
                "mask_ids": "0 background, 1 Cyst, 2 Tumor/Mass; 3 Stone unavailable",
                "intensity_window_hu": "[-200, 300] fixed linear grayscale",
                "display_orientation": "axial RAS canonical; transpose and reverse R/A axes; anterior top; patient right display-left",
                "annotation_provenance": "RCC-AID source; model-initialized and human-corrected per source protocol",
            })
        if scan_index % 5 == 0 or scan_index == len(rows):
            print("exported axial slices from {}/{} RCC-AID scans".format(scan_index, len(rows)), flush=True)
        del volume, source_mask, target
    slice_manifest = output / "slice_manifest.csv"
    if manifest_rows:
        with slice_manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(manifest_rows[0]))
            writer.writeheader()
            writer.writerows(manifest_rows)
    return {split: {key: int(value) for key, value in values.items()}
            for split, values in counts.items()}


def audit_project_overlap(output: Path, project_data: Path) -> dict[str, int | str | bool]:
    """Compare external slices only with frozen project train/val images.

    Test paths are filtered out before image files are opened. Similarity is a
    leakage screening proxy because the external CTs use a fixed HU window and
    the project images are rendered JPEGs.
    """
    import numpy as np
    from PIL import Image
    from src.kidney_ct.dedup import _perceptual_hash
    from src.kidney_ct.pixel_data import PixelSettings, pixel_descriptor

    split_path = project_data / "metadata" / "splits.csv"
    split_by_path = {}
    with split_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] in {"train", "val"} and row["is_duplicate_excluded"] == "false":
                if row.get("exclusion_reason", "none") == "none":
                    split_by_path[row["relative_path"]] = row["split"]
    if not split_by_path:
        raise ValueError("No eligible frozen train/validation project images found")
    pixel = PixelSettings.load(Path("configs/config.yaml"))
    base_paths, base_splits, base_vectors, base_hashes = [], [], [], []
    for index, (relative, split) in enumerate(sorted(split_by_path.items()), 1):
        path = project_data / relative
        with Image.open(path) as image:
            decoded = image.convert("L")
            raw = np.asarray(decoded)
            base_hashes.append(hashlib.sha256(
                "L:{}:{}:".format(raw.shape[1], raw.shape[0]).encode() + raw.tobytes()).hexdigest())
            base_vectors.append(pixel_descriptor(decoded, pixel.size, pixel.body_threshold,
                                                 pixel.min_body_fraction))
        base_paths.append(relative)
        base_splits.append(split)
        if index % 2000 == 0:
            print("fingerprinted {}/{} frozen train/validation project images".format(
                index, len(split_by_path)), flush=True)
    base_matrix = np.stack(base_vectors).astype(np.float32, copy=False)
    base_phashes = np.empty(len(base_paths), dtype=np.uint64)
    # Reopen only train/validation files; the sealed test partition is not read.
    for index, relative in enumerate(base_paths):
        with Image.open(project_data / relative) as image:
            base_phashes[index] = _perceptual_hash(image)
    slice_manifest = output / "slice_manifest.csv"
    with slice_manifest.open(encoding="utf-8", newline="") as stream:
        external_rows = list(csv.DictReader(stream))
    external_paths, external_splits, external_patients = [], [], []
    external_vectors, external_hashes, external_phashes = [], [], []
    for index, row in enumerate(external_rows, 1):
        path = output / row["image"]
        with Image.open(path) as image:
            decoded = image.convert("L")
            raw = np.asarray(decoded)
            external_hashes.append(hashlib.sha256(
                "L:{}:{}:".format(raw.shape[1], raw.shape[0]).encode() + raw.tobytes()).hexdigest())
            external_vectors.append(pixel_descriptor(decoded, pixel.size, pixel.body_threshold,
                                                     pixel.min_body_fraction))
            external_phashes.append(_perceptual_hash(image))
        external_paths.append(row["image"])
        external_splits.append(row["split"])
        external_patients.append(row["patient_id"])
        if index % 500 == 0:
            print("fingerprinted {}/{} RCC-AID slices".format(index, len(external_rows)), flush=True)
    exact_project = {value: index for index, value in enumerate(base_hashes)}
    exact_hits = []
    for index, value in enumerate(external_hashes):
        if value in exact_project:
            match = exact_project[value]
            exact_hits.append((index, match))
    external_matrix = np.stack(external_vectors).astype(np.float32, copy=False)
    correlations = external_matrix @ base_matrix.T
    hamming = np.bitwise_count(
        np.asarray(external_phashes, dtype=np.uint64)[:, None] ^ base_phashes[None, :]
    )
    exact_set = {(first, second) for first, second in exact_hits}
    candidates = set(exact_set)
    for first in range(len(external_rows)):
        near = np.flatnonzero(hamming[first] <= 6)
        strong = np.flatnonzero(correlations[first] >= 0.98)
        candidates.update((first, int(second)) for second in near)
        candidates.update((first, int(second)) for second in strong)
    report_rows = []
    for first, second in sorted(candidates):
        ncc = float(correlations[first, second])
        distance = int(hamming[first, second])
        exact = (first, second) in exact_set
        report_rows.append({
            "external_slice": external_paths[first], "external_patient": external_patients[first],
            "external_split": external_splits[first], "project_image": base_paths[second],
            "project_split": base_splits[second], "decoded_pixels_exact": str(exact).lower(),
            "phash_hamming": distance, "normalized_correlation": ncc,
            "interpretation": "exact rendered duplicate" if exact else (
                "strong similarity review candidate" if ncc >= 0.98 else "perceptual candidate; not identity proof"),
        })
    audit_path = output / "cross_source_similarity_candidates.csv"
    fields = list(report_rows[0]) if report_rows else [
        "external_slice", "external_patient", "external_split", "project_image", "project_split",
        "decoded_pixels_exact", "phash_hamming", "normalized_correlation", "interpretation"]
    with audit_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report_rows)
    return {
        "project_images_opened": len(base_paths), "project_test_images_opened": 0,
        "external_slices_compared": len(external_rows),
        "exact_decoded_pixel_pairs": len(exact_set),
        "similarity_candidates": len(report_rows),
        "strong_ncc_candidates": sum(float(row["normalized_correlation"]) >= 0.98 for row in report_rows),
        "phash_candidates": sum(int(row["phash_hamming"]) <= 6 for row in report_rows),
        "audit_file": audit_path.name,
        "protocol": "compare only project train/val; exact grayscale pixel SHA, DCT pHash and normalized pixel-descriptor NCC",
    }


def build(output: Path, metadata_path: Path, labels_zip: Path, seed: int, workers: int) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    files = api_files()
    image_file = files[IMAGE_KEY]
    rows = plan(labels_zip, metadata_path, seed)
    patient_splits = {r["patient_id"]: r["split"] for r in rows}
    if set(patient_splits.values()) != {"train", "external_validation"}:
        raise ValueError("Expected both patient-disjoint development partitions")
    train_patients = {p for p, s in patient_splits.items() if s == "train"}
    val_patients = {p for p, s in patient_splits.items() if s == "external_validation"}
    if train_patients & val_patients:
        raise ValueError("Patient leakage across external partitions")
    (output / "manifest.csv").parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) + ["image_bytes", "image_sha256", "image_zip_crc32",
                              "mask_bytes", "mask_sha256"]
    manifest_path = output / "manifest.csv"
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8", newline="") as stream:
            old_rows = list(csv.DictReader(stream))
        if {row["series_instance_uid"] for row in old_rows} != {row["series_instance_uid"] for row in rows}:
            raise FileExistsError("Existing RCC-AID manifest differs; choose a new output directory")
    elif any(output.iterdir()):
        raise FileExistsError(f"Output has unrelated files: {output}")
    else:
        with manifest_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    work = []
    for row in rows:
        work.append((row, output / row["image_path"]))
    result_by_member: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(download_member, image_file["links"]["self"], image_file["size"],
                        row["image_member"], destination): row
            for row, destination in work
        }
        for index, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            result_by_member[row["image_member"]] = future.result()
            if index % 4 == 0 or index == len(futures):
                print(f"verified {index}/{len(futures)} RCC-AID CT volumes", flush=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            info = result_by_member[row["image_member"]]
            source_mask = labels_zip.parent / "labels" / Path(row["mask_member"]).name
            destination_mask = output / row["mask_path"]
            destination_mask.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_mask, destination_mask)
            mask_hash = sha256(destination_mask)
            if mask_hash != sha256(source_mask):
                raise OSError(f"Mask changed while copying: {row['mask_member']}")
            row.update(image_bytes=info["bytes"], image_sha256=info["sha256"],
                       image_zip_crc32=info["zip_crc32"], mask_bytes=destination_mask.stat().st_size,
                       mask_sha256=mask_hash)
            writer.writerow(row)
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Install nibabel and numpy to verify volume geometry") from exc
    for row in rows:
        image_path, mask_path = output / row["image_path"], output / row["mask_path"]
        image_nii, mask_nii = nib.load(str(image_path)), nib.load(str(mask_path))
        expected_shape = tuple(int(axis.strip()) for axis in row["shape"].strip("() ").replace("x", ",").split(",") if axis.strip())
        if image_nii.shape != mask_nii.shape or image_nii.shape != expected_shape:
            raise ValueError(f"Image/mask NIfTI shape mismatch for {row['series_instance_uid']}")
        if not np.allclose(image_nii.affine, mask_nii.affine, atol=1e-4, rtol=1e-5):
            raise ValueError(f"Image/mask NIfTI affine mismatch for {row['series_instance_uid']}")
    summary = {
        "source": "RCC-AID Renal Cell Carcinoma AI Dataset for Medical Imaging Research",
        "record_doi": "10.5281/zenodo.20719257", "record_url": RECORD,
        "source_image_archive": {"checksum": image_file["checksum"], "bytes": image_file["size"],
                                 "retrieval": "selected members via HTTP byte ranges"},
        "source_mask_archive_sha256": sha256(labels_zip),
        "split_unit": "PatientID", "seed": seed,
        "train_patients": len(train_patients), "external_validation_patients": len(val_patients),
        "train_scans": sum(r["split"] == "train" for r in rows),
        "external_validation_scans": sum(r["split"] == "external_validation" for r in rows),
        "selected_patients": len(patient_splits),
        "selected_scans_with_cysts": sum(r["cyst_present"] == "true" for r in rows),
        "selected_scans_without_cyst_but_same_patient": sum(r["cyst_present"] == "false" for r in rows),
        "patient_overlap": False, "sealed_project_test_accessed": False,
        "label_provenance": "source dataset reports model-initialized masks corrected by trained students and uncertain cases reviewed by radiologist; no claim of independent review for every boundary",
        "domain_limit": "contrast-enhanced 3D NIfTI volumes; project cohort is 2D JPEG with mixed orientation and uncalibrated intensities",
        "class_limit": "external RCC-AID adds Cyst and Tumor/Mass only; it provides no Stone labels",
        "license": {"annotations": "CC BY 4.0", "TCGA source images": "CC BY 3.0"},
        "license_attribution_required": True,
        "not_added_to_project_data": True,
        "manifest_sha256": sha256(manifest_path),
    }
    summary["slice_exports"] = export_slices(rows, output)
    summary["slice_manifest_sha256"] = sha256(output / "slice_manifest.csv")
    summary["cross_source_similarity"] = audit_project_overlap(output, metadata_path.parent.parent)
    summary["cross_source_audit_sha256"] = sha256(output / "cross_source_similarity_candidates.csv")
    (output / "provenance.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path(".local_archive/rcc_aid/metadata.csv"))
    parser.add_argument("--labels", type=Path, default=Path(".local_archive/rcc_aid/labels.zip"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 12:
        parser.error("Use 1 to 12 concurrent range downloads")
    try:
        result = build(args.out, args.metadata, args.labels, args.seed, args.workers)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"RCC-AID import failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
