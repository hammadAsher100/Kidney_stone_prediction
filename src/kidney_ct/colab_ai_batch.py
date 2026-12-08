"""Export unapproved BiomedParse and SAM proposals for indexed CT batches."""

import argparse
import csv
from dataclasses import replace
from io import BytesIO, StringIO
import json
import logging
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import yaml

from .annotation_data import ABNORMAL, PIXEL_LABELS, AnnotationItem, AnnotationSettings, read_rows
from .annotation_geometry import COLORS, read_geometry, read_mask
from .annotation_proposal import SamBoxPredictor
from .auto_trial import METHODS, review_sheet, run_trial_images, trial_root
from .biomedparse_v1 import CPU_ADAPTATION, load_text_predictor, model_record
from .files import atomic_bytes, digest, staging_file, write_csv

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
LOG = logging.getLogger(__name__)


def stage_batch(folder: Path, batch: str, data: Path | None, *, limit: int = 0,
                excluded: set[str] | None = None) -> tuple[list[AnnotationItem], str]:
    """Authenticate ZIP membership and decode only images selected for proposal generation."""
    if re.fullmatch(r"batch_[0-9]+_(?:(?:train|val|test)_(?:cyst|tumor|stone)|pilot)", batch) is None:
        raise ValueError("Select a batch by its indexed name, without .zip.")
    matches = [row for row in read_rows(folder / "batches_index.csv") if row["batch"] == batch]
    if len(matches) != 1 or matches[0]["split"] not in ({"train"} if excluded is None else {"train", "val", "test"}):
        raise ValueError(f"{batch}: held-out proposals require a verified reference exclusion list.")
    entry = matches[0]
    source = folder / f"{batch}.zip"
    if source.stat().st_size != int(entry["size_bytes"]) or digest(source) != entry["zip_sha256"]:
        raise ValueError(f"{batch}: ZIP differs from batches_index.csv.")
    with ZipFile(source) as archive:
        members = archive.namelist()
        if len(members) != len(set(members)):
            raise ValueError(f"{batch}: duplicate ZIP member.")
        images = {}
        for member in set(members) - {"cohort.csv", "schema_example.json"}:
            path = PurePosixPath(member)
            if len(path.parts) != 2 or path.parts[0] != "images" or path.suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError(f"{batch}: unexpected ZIP member.")
            if path.stem in images:
                raise ValueError(f"{batch}: duplicate image stem.")
            images[path.stem] = member
        rows = list(csv.DictReader(StringIO(archive.read("cohort.csv").decode("utf-8-sig"))))
        if len(rows) != int(entry["n_images"]) or len(rows) != len(images) or {
            row["stem"] for row in rows
        } != set(images):
            raise ValueError(f"{batch}: cohort and image membership disagree.")
        if excluded is not None and excluded & set(images):
            raise ValueError(f"{batch}: contains blinded reference stems.")
        items = []
        for row in rows[:limit or None]:
            stem, category = row["stem"], row["class"]
            if (row["split"] != entry["split"] or category not in ABNORMAL
                    or entry["class"] not in (category, "Mixed")
                    or not re.fullmatch(rf"{category.lower()}_[0-9]{{5}}", stem)):
                raise ValueError(f"{batch}: invalid abnormal cohort row.")
            relative = Path("images") / category / PurePosixPath(images[stem]).name
            width = height = 0
            if data is not None:
                content = archive.read(images[stem])
                with Image.open(BytesIO(content)) as image:
                    width, height = image.size
                    image.verify()
                destination = data / relative
                if destination.is_file() and destination.read_bytes() != content:
                    raise ValueError(f"{destination.name}: existing staged image differs from ZIP.")
                if not destination.is_file():
                    atomic_bytes(destination, content)
            items.append(AnnotationItem(relative.as_posix(), category, row["split"], stem,
                                        width, height, entry["zip_sha256"]))
    return items, entry["zip_sha256"]


def export_review_annotations(settings: AnnotationSettings, items: list[AnnotationItem]) -> None:
    """Publish independent COCO proposal sets and labeled box overlays for review."""
    output = trial_root(settings)
    results = {(row["method"], row["target"], row["stem"]): row for row in read_rows(output / "trial_log.csv")}
    for method, targets in METHODS.items():
        images, annotations = [], []
        for image_id, item in enumerate(items, 1):
            with Image.open(settings.data / item.image) as source:
                original = source.convert("RGB")
            image = original.copy()
            boxes = []
            stem = Path(item.image).stem
            images.append({"id": image_id, "file_name": f"trial_images/{item.image}",
                           "width": item.width, "height": item.height})
            for target in targets:
                if results[method, target, stem]["status"] != "ai_proposed":
                    continue
                labelled = replace(item, category=target)
                relative = Path(method) / target / stem
                polygons = read_geometry(output / "polygons" / relative.with_suffix(".json"), labelled, "polygon")
                labels = read_mask(output / "masks" / relative.with_suffix(".png"), labelled)
                binary = Image.fromarray((labels != 0).astype("uint8") * 255)
                destination = output / "binary_masks" / relative.with_suffix(".png")
                if not destination.exists():
                    with staging_file(destination) as stage:
                        binary.save(stage, format="PNG")
                        stage.replace(destination)
                left, top, right, bottom = binary.getbbox()
                color = COLORS[target]
                tinted = Image.blend(original, Image.new("RGB", original.size, color), .45)
                image.paste(tinted, mask=binary)
                boxes.append((left, top, right - 1, bottom - 1, color, target))
                annotations.append({
                    "id": len(annotations) + 1, "image_id": image_id, "category_id": PIXEL_LABELS[target],
                    "bbox": [left, top, right - left, bottom - top], "area": int((labels != 0).sum()),
                    "segmentation": [[coord for point in polygon for coord in point]
                                     for polygon in polygons.polygons],
                    "iscrowd": 0, "status": "ai_proposed",
                })
            draw = ImageDraw.Draw(image)
            for left, top, right, bottom, color, target in boxes:
                draw.rectangle((left, top, right, bottom), outline=color, width=2)
                draw.text((left, max(0, top - 12)), target, fill="white", stroke_width=1, stroke_fill="black")
            destination = output / "boxed_overlays" / method / f"{stem}.png"
            if not destination.exists():
                with staging_file(destination) as stage:
                    image.save(stage, format="PNG")
                    stage.replace(destination)
        payload = {"info": {"description": f"{method} automatic proposals for review", "status": "ai_proposed"},
                   "images": images, "annotations": annotations,
                   "categories": [{"id": PIXEL_LABELS[label], "name": label.lower()} for label in targets]}
        destination = output / f"coco_{method}.json"
        if not destination.exists():
            atomic_bytes(destination, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def _run_batch(args, settings: AnnotationSettings, options: dict, excluded: set[str] | None,
               batch: str, model_loader) -> int:
    run_name = batch + (f"_pilot_{args.limit}" if args.limit else "")
    batch_root = args.work_dir / run_name
    settings = replace(settings, device=args.device, data=batch_root / "trial_images", outputs=batch_root / "outputs")
    output = trial_root(settings)
    complete = (output / "trial_log.csv").is_file()
    if not complete:
        predict, box_model = model_loader()
    items, batch_hash = stage_batch(args.batch_dir, batch, settings.data, limit=args.limit, excluded=excluded)
    if complete:
        previous = json.loads((output / "run.json").read_text(encoding="utf-8"))
        if (previous["model"].get("batch_zip_sha256") != batch_hash
                or previous["model"].get("device", "cuda") != args.device):
            raise ValueError("Saved proposals were made with a different ZIP or device.")
        stems = [Path(item.image).stem for item in items]
        for method, targets in METHODS.items():
            for target in targets:
                review_sheet(output, stems, method, target)
    else:
        run_trial_images(settings, items, predict, box_model, "SAM ViT-B",
                         set(options["published_ct_prompts"]), options,
                         {**model_record(), "batch": batch, "batch_zip_sha256": batch_hash,
                          "device": args.device, "cpu_adaptation": CPU_ADAPTATION if args.device == "cpu" else None},
                         allow_heldout_proposals=excluded is not None)
    export_review_annotations(settings, items)
    LOG.info("Exported %s (%d images). Summary at %s", batch, len(items), output / "trial_summary.csv")
    return len(items)


def _report_queue(work_dir: Path, batches: list[str]) -> None:
    """Make coverage auditable even when a CT produced no usable proposal."""
    output_rows = []
    for batch in batches:
        output = work_dir / batch / "outputs" / "auto_trial"
        by_stem: dict[str, list[dict[str, str]]] = {}
        for row in read_rows(output / "trial_log.csv"):
            by_stem.setdefault(row["stem"], []).append(row)
        for stem, rows in by_stem.items():
            category = rows[0]["class"]
            matching = [row for row in rows if row["target"] == category]
            methods = [row["method"] for row in matching if row["status"] == "ai_proposed"]
            output_rows.append({"batch": batch, "stem": stem, "class": category,
                                "status": "ai_proposed" if methods else "not_proposed",
                                "proposal_methods": ",".join(methods),
                                "trial_log": (output / "trial_log.csv").relative_to(work_dir).as_posix()})
    write_csv(work_dir / "annotation_coverage.csv", output_rows[0], output_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--batch")
    selection.add_argument("--all-indexed", action="store_true")
    parser.add_argument("--reference-set", type=Path, help="Required blinded-reference CSV for held-out batches")
    parser.add_argument("--config", type=Path, default=Path("trial_config.yaml"))
    parser.add_argument("--work-dir", type=Path, default=Path("batch_work"))
    parser.add_argument("--model-root", type=Path, default=Path("."))
    parser.add_argument("--verify-index", action="store_true", help="Verify membership without model loading or extraction")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--limit", type=int, default=0,
                        help="Process the first N indexed images as a separate pilot; 0 runs the selected batch")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    args.work_dir = args.work_dir.resolve()
    root = args.model_root.resolve()
    config = args.config
    settings = AnnotationSettings.load(config)
    options = yaml.safe_load(config.read_text(encoding="utf-8"))["auto_trial"]
    if args.limit < 0 or (args.all_indexed and args.limit):
        parser.error("--limit must be nonnegative and is available for a single selected batch only.")
    if args.all_indexed and args.reference_set is None:
        parser.error("--all-indexed requires --reference-set.")
    excluded = {Path(row["image"]).stem for row in read_rows(args.reference_set)} if args.reference_set else None
    if excluded is not None and len(excluded) != args_reference_count(settings):
        parser.error("The reference CSV does not contain the full set of distinct blinded reference stems.")
    names = [row["batch"] for row in read_rows(args.batch_dir / "batches_index.csv")] if args.all_indexed else [args.batch]
    if not names or len(names) != len(set(names)):
        raise ValueError("The selected batch index is empty or has duplicate names.")
    seen = set()
    for name in names:
        items, _ = stage_batch(args.batch_dir, name, None, excluded=excluded)
        stems = {Path(item.image).stem for item in items}
        if seen & stems:
            raise ValueError(f"{name}: image membership overlaps another selected batch.")
        seen.update(stems)
    LOG.info("Verified %d batches and %d distinct images.", len(names), len(seen))
    if args.verify_index:
        return

    models = None

    def load_models():
        nonlocal models
        if models is not None:
            return models
        source = root / "BiomedParse"
        predict = load_text_predictor(source, settings.checkpoint.parent / "biomedparse_v1.pt",
                                      root / "clip_tokenizer", device=args.device)
        example = source / "examples/Part_1_516_pathology_breast.png"
        with Image.open(example) as image:
            rgb = np.array(image.convert("RGB"))
        prompts = ("neoplastic cells", "inflammatory cells")
        probabilities = predict.predict_many(rgb, list(prompts))
        if any(mask.shape != rgb.shape[:2] or not np.isfinite(mask).all() for mask in probabilities):
            raise ValueError("Bundled BiomedParse example failed the output check.")
        if not any(np.any(mask > .5) for mask in probabilities):
            raise ValueError("Bundled BiomedParse example returned no foreground pixels.")
        LOG.info("Bundled BiomedParse example passed the shape and foreground checks.")
        models = predict, SamBoxPredictor(replace(settings, device=args.device))
        return models

    total = sum(_run_batch(args, settings, options, excluded, name, load_models) for name in names)
    if args.all_indexed:
        _report_queue(args.work_dir, names)
    LOG.info("Finished exporting %d images across %d batches.", total, len(names))


def args_reference_count(settings: AnnotationSettings) -> int:
    return len(ABNORMAL) * settings.blinded_reference_per_class


if __name__ == "__main__":
    main()
