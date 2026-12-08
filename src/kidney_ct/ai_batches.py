"""Export immutable batches of eligible cohort images for AI annotation."""

import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO, StringIO
import json
import logging
from pathlib import Path, PurePosixPath
import random
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from .annotation_data import AnnotationSettings, _image_name, read_rows
from .files import digest, staging_file, write_csv

LOG = logging.getLogger(__name__)
ORDER = ("test", "val", "train")
CLASSES = ("Cyst", "Tumor", "Stone")
COHORT_FIELDS = ("stem", "class", "split")
INDEX_FIELDS = ("batch", "class", "split", "n_images", "zip_sha256", "size_bytes")


@dataclass(frozen=True)
class BatchImage:
    path: PurePosixPath
    category: str
    split: str
    sha256: str

    def row(self) -> dict[str, str]:
        return {"stem": self.path.stem, "class": self.category, "split": self.split}


def _by_image(path: Path, field: str = "image") -> dict[str, dict[str, str]]:
    rows = read_rows(path)
    indexed = {row[field]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"{path.name}: repeated image paths.")
    return indexed


def _inventory(settings: AnnotationSettings) -> tuple[dict[str, BatchImage], set[str], set[str]]:
    """Join cohort assignment and mask history before reading any image bytes."""
    meta = settings.metadata
    refs = {PurePosixPath(row["image"]).stem.casefold() for row in read_rows(meta / "reference_set.csv")}
    assignments = _by_image(meta / "assignments.csv")
    reviews = _by_image(meta / "annotation_log.csv")
    manifest = _by_image(meta / "copy_manifest.csv", "new_relative_path")
    known, eligible = {}, set()
    for image, row in _by_image(meta / "annotation_set.csv").items():
        category, split = row["class"], row["split"]
        path = _image_name(image, category)
        if category == "Normal":
            continue
        assignment = assignments.get(image)
        record = manifest.get(image)
        review = reviews.get(image)
        if (split not in ORDER or not assignment or not record or not review
                or any(assignment[key] != row[key] for key in ("class", "split", "cohort_round"))
                or record["class"] != category or not re.fullmatch(r"[a-f0-9]{64}", record["sha256"])):
            raise ValueError(f"{image}: cohort, assignment, review, or manifest records disagree.")
        stem = path.stem.casefold()
        if stem in known:
            raise ValueError(f"{image}: repeated abnormal stem.")
        known[stem] = BatchImage(path, category, split, record["sha256"])
        mask = settings.data / "masks" / category / f"{path.stem}.png"
        corrected = (review["status"] in {"human_corrected", "approved"} or review.get("correction_sha256")
                     or review.get("approved_mask_sha256") or mask.is_file())
        if stem not in refs and not corrected:
            eligible.add(stem)
    return known, eligible, refs


def _schema(settings: AnnotationSettings, eligible: list[BatchImage]) -> bytes:
    """Use a safe LabelMe example without embedding a cohort image in the schema."""
    for item in eligible:
        for directory in ("annotations", "prompts", "ai_proposals"):
            path = settings.data / directory / item.category / item.path.with_suffix(".json").name
            if path.is_file():
                example = json.loads(path.read_text(encoding="utf-8"))
                if (example.get("version") == settings.labelme_version and example.get("shapes")
                        and "imageData" in example and example["imageData"] is None
                        and PurePosixPath(example.get("imagePath", "").replace(chr(92), "/")).stem == item.path.stem
                        and all(shape.get("shape_type") == "polygon" for shape in example["shapes"])):
                    example = {
                        "version": example["version"], "flags": {}, "imagePath": "fixture.png",
                        "imageData": None, "imageHeight": example["imageHeight"], "imageWidth": example["imageWidth"],
                        "shapes": [{"label": item.category.lower(), "points": shape["points"], "group_id": None,
                                    "description": "", "shape_type": "polygon", "flags": {}, "mask": None}
                                   for shape in example["shapes"]],
                    }
                    LOG.info("Schema uses a LabelMe %s polygon JSON with its image link replaced.", settings.labelme_version)
                    return (json.dumps(example, indent=2) + "\n").encode("utf-8")
    try:
        import labelme
        from labelme.label_file import LabelFile
    except ImportError as exc:
        raise ValueError("Generating the schema fixture requires LabelMe. Run with the annotation environment.") from exc
    if labelme.__version__ != settings.labelme_version:
        raise ValueError(f"Expected LabelMe {settings.labelme_version}, found {labelme.__version__}.")
    with TemporaryDirectory() as directory:
        target = Path(directory) / "fixture.json"
        LabelFile().save(
            str(target),
            shapes=[{"label": "stone", "points": [[4, 4], [26, 4], [18, 23]], "group_id": None,
                     "description": "", "shape_type": "polygon", "flags": {}, "mask": None}],
            imagePath="fixture.png", imageHeight=32, imageWidth=36,
        )
        LOG.info("No eligible LabelMe polygon JSON found. Schema generated from the fixture with LabelMe %s.",
                 labelme.__version__)
        return target.read_bytes()


def _archive(settings: AnnotationSettings, items: list[BatchImage], schema: bytes) -> bytes:
    """Preserve the source encoding and use fixed ZIP metadata for reproducibility."""
    content = BytesIO()
    cohort = StringIO(newline="")
    writer = csv.DictWriter(cohort, fieldnames=COHORT_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(image.row() for image in items)
    with ZipFile(content, "w") as archive:
        for item in items:
            archive.writestr(ZipInfo(f"images/{item.path.name}"), (settings.data / item.path).read_bytes())
        archive.writestr(ZipInfo("cohort.csv"), cohort.getvalue().encode("utf-8"))
        archive.writestr(ZipInfo("schema_example.json"), schema)
    return content.getvalue()


def _verify(path: Path, known: dict[str, BatchImage], refs: set[str]) -> tuple[list[BatchImage], bytes]:
    """Verify the exact ZIP members and hash uncompressed image bytes against the manifest."""
    with ZipFile(path) as archive:
        schema = archive.read("schema_example.json")
        example = json.loads(schema)
        if not example.get("version") or not example.get("shapes") or example.get("imageData") is not None:
            raise ValueError(f"{path.name}: invalid or image-bearing schema.")
        records = csv.DictReader(StringIO(archive.read("cohort.csv").decode("utf-8")))
        if tuple(records.fieldnames or ()) != COHORT_FIELDS:
            raise ValueError(f"{path.name}: unexpected cohort CSV columns.")
        expected = {"cohort.csv", "schema_example.json"}
        items = []
        for row in records:
            stem = row["stem"].casefold()
            item = known.get(stem)
            if not item or stem in refs or item.row() != row:
                raise ValueError(f"{path.name}: ineligible cohort record ({stem}).")
            name = f"images/{item.path.name}"
            if name in expected or hashlib.sha256(archive.read(name)).hexdigest() != item.sha256:
                raise ValueError(f"{path.name}: duplicate member or SHA-256 mismatch ({name}).")
            expected.add(name)
            items.append(item)
        if not items or set(archive.namelist()) != expected or len(archive.namelist()) != len(expected):
            raise ValueError(f"{path.name}: ZIP members do not match its cohort CSV.")
    return items, schema


def _index(path: Path, items: list[BatchImage]) -> dict[str, str]:
    categories = {item.category for item in items}
    splits = {item.split for item in items}
    if len(splits) != 1 or (len(categories) != 1 and not path.stem.startswith("batch_00_pilot")):
        raise ValueError(f"{path.name}: non-pilot batches must use a single class and split.")
    return dict(zip(INDEX_FIELDS, (path.stem, next(iter(categories)) if len(categories) == 1 else "Mixed",
                                  next(iter(splits)), str(len(items)), digest(path), str(path.stat().st_size))))


def make_ai_batches(settings: AnnotationSettings, batch_size: int, zip_max_mb: float) -> list[dict[str, str]]:
    """Append verified batches and keep every previously published ZIP byte intact."""
    if (type(batch_size) is not int or batch_size < 1 or type(zip_max_mb) not in (float, int)
            or not 0 < zip_max_mb < float("inf")):
        raise ValueError("AI batch size must be a positive integer and ZIP limit a positive number of MB.")
    limit = int(zip_max_mb * 1_000_000)
    known, eligible, refs = _inventory(settings)
    output = settings.outputs / "ai_batches"
    index_path = output / "batches_index.csv"
    indexed = {row["batch"]: row for row in read_rows(index_path)} if index_path.is_file() else {}
    used = set()
    rows = []
    schema = None
    pilot_count = 0
    next_number = 1
    paths = []
    for path in output.glob("batch_*.zip"):
        match = re.fullmatch(r"batch_(\d+)_.+", path.stem)
        if not match:
            raise ValueError(f"Unexpected AI batch name {path.name}.")
        paths.append((int(match[1]), path))
    for number, path in sorted(paths):
        if path.stat().st_size > limit:
            raise ValueError(f"{path.name}: immutable ZIP exceeds the configured limit. Restore the previous limit.")
        items, existing_schema = _verify(path, known, refs)
        if schema is None:
            schema = existing_schema
        row = _index(path, items)
        if indexed.pop(path.stem, row) != row:
            raise ValueError(f"{path.name}: existing ZIP differs from its recorded index.")
        stems = {item.path.stem for item in items}
        if used & stems:
            raise ValueError(f"{path.name}: a stem already appears in another batch.")
        used.update(stems)
        rows.append(row)
        if number == 0:
            pilot_count += len(items)
        next_number = max(next_number, number + 1)
    if pilot_count not in (0, 10):
        raise ValueError("Existing pilot parts do not contain exactly 10 images. Inspect the partial export.")
    if indexed:
        raise ValueError(f"Indexed AI ZIPs are missing: {', '.join(sorted(indexed))}.")
    remaining = [known[stem] for stem in sorted(eligible - used)]
    if remaining:
        schema = schema or _schema(settings, remaining)

    def plan_chunks(items: list[BatchImage]) -> list[tuple[list[BatchImage], bytes]]:
        data = _archive(settings, items, schema)
        if len(data) <= limit:
            return [(items, data)]
        if len(items) == 1:
            raise ValueError(f"{items[0].path.name} cannot fit the ZIP limit of {limit:,} bytes.")
        middle = len(items) // 2
        return plan_chunks(items[:middle]) + plan_chunks(items[middle:])

    def publish(name: str, chunk: list[BatchImage], content: bytes) -> None:
        target = output / f"{name}.zip"
        with staging_file(target) as staged:
            staged.write_bytes(content)
            verified, _ = _verify(staged, known, refs)
            if chunk != verified or target.exists():
                raise ValueError(f"{target.name}: cannot publish a changed or existing batch.")
            staged.rename(target)
        rows.append(_index(target, chunk))

    if not pilot_count and remaining:
        rng = random.Random(settings.seed)
        test = [item for item in remaining if item.split == "test"]
        pilot = []
        for category, count in (("Stone", 4), ("Cyst", 3), ("Tumor", 3)):
            pool = [item for item in test if item.category == category]
            pilot.extend(rng.sample(pool, min(count, len(pool))))
        spare = [item for item in test if item not in pilot]
        pilot.extend(rng.sample(spare, min(len(spare), 10 - len(pilot))))
        if len(pilot) != 10:
            raise ValueError(f"The pilot requires 10 eligible test images, but only {len(pilot)} are available.")
        chunks = plan_chunks(pilot)
        for part, (chunk, content) in enumerate(chunks, 1):
            suffix = f"_part_{part:02d}" if len(chunks) > 1 else ""
            publish(f"batch_00_pilot{suffix}", chunk, content)
        remaining = [item for item in remaining if item not in pilot]

    for split in ORDER:
        for category in CLASSES:
            images = [item for item in remaining if item.split == split and item.category == category]
            for start in range(0, len(images), batch_size):
                for chunk, content in plan_chunks(images[start:start + batch_size]):
                    publish(f"batch_{next_number:02d}_{split}_{category.lower()}", chunk, content)
                    next_number += 1
    if not index_path.is_file() or read_rows(index_path) != rows:
        write_csv(index_path, INDEX_FIELDS, rows)
    for row in rows:
        LOG.info("%s | %s | %s | %s images | %s bytes", row["batch"], row["class"], row["split"],
                 row["n_images"], row["size_bytes"])
    return rows
