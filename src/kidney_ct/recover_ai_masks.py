"""Run the second pass independently of the production annotation ledger."""

import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
import yaml

from .annotation_data import ABNORMAL, AnnotationItem, AnnotationSettings, read_rows
from .annotation_geometry import clean_polygon, polygon_mask, read_geometry, write_png, write_proposal
from .annotation_proposal import SamBoxPredictor
from .auto_trial import _text_region
from .biomedparse_v1 import CPU_ADAPTATION, load_text_predictor, model_record
from .files import atomic_bytes, digest, staging_file, write_csv

LOG = logging.getLogger(__name__)
FIELDS = ("stem", "image", "class", "split", "source", "status", "method",
          "evidence", "confidence", "seconds")
KIDNEY_PROMPTS = ["left kidney", "right kidney"]


def recovery_items(settings: AnnotationSettings, coverage: Path, retired: Path):
    """Restrict the rerun to known gaps and the explicitly retired references."""
    cohort = read_rows(settings.metadata / "annotation_set.csv")
    by_stem = {Path(row["image"]).stem: row for row in cohort if row["class"] in ABNORMAL}
    old_coverage = read_rows(coverage)
    references = read_rows(retired)
    all_stems = [row["stem"] for row in old_coverage] + [Path(row["image"]).stem for row in references]
    if len(set(all_stems)) != len(all_stems) or set(all_stems) != set(by_stem):
        raise ValueError("Batch coverage and retired references must partition the abnormal cohort.")
    selected = [(row["stem"], "missing_batch_mask") for row in old_coverage if row["status"] == "not_proposed"]
    selected.extend((Path(row["image"]).stem, "retired_reference") for row in references)
    for stem, source in sorted(selected, key=lambda entry: (by_stem[entry[0]]["class"] == "Stone", entry[0])):
        row = by_stem[stem]
        yield AnnotationItem(row["image"], row["class"], row["split"], row["group_id"], int(row["width"]),
                             int(row["height"]), row["split_sha256"], int(row["cohort_round"])), source


def _bbox(mask: np.ndarray, pad: int = 0) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(mask.shape[1], int(xs.max()) + pad + 1), min(mask.shape[0], int(ys.max()) + pad + 1))


def _stone_panel(root: Path, stem: str, gray: np.ndarray, kidneys: list[np.ndarray]) -> None:
    """Prepare display stretches and coordinate-tracked crops for manual tracing."""
    body = _bbox(gray > 25) or (0, 0, gray.shape[1], gray.shape[0])
    mid = (body[0] + body[2]) // 2
    fallbacks = [(mid, body[1], body[2], body[3]), (body[0], body[1], mid, body[3])]
    regions = [_bbox(kidney, 18) for kidney in kidneys]
    boxes = [None, *(box or fallback for box, fallback in zip(regions, fallbacks))]
    canvas = Image.new("RGB", (1008, 1010), "#182126")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), stem, fill="white")
    geometry = []
    for row, (box, title) in enumerate(zip(boxes, ["Full CT", "Left kidney", "Right kidney"])):
        if row and not regions[row - 1]:
            title += " (side view; kidney prompt empty)"
        for column, (low, high) in enumerate(((0, 255), (47, 200), (112, 255))):
            display = np.clip((gray.astype(np.float32) - low) * 255 / (high - low), 0, 255).astype(np.uint8)
            view = Image.fromarray(display)
            if box:
                view = view.crop(box)
            tile = ImageOps.contain(view, (330, 300), Image.Resampling.NEAREST)
            x, y = 336 * column, 20 + 330 * row
            draw.text((x + 4, y + 2), f"{title} | {low}-{high}", fill="white")
            origin = (x + (336-tile.width)//2, y + 24 + (300-tile.height)//2)
            canvas.paste(tile, origin)
            if column == 0:
                geometry.append({"origin": origin, "size": tile.size})
    with staging_file(root / "stone_review" / f"{stem}.png") as target:
        canvas.save(target, format="PNG")
        target.replace(root / "stone_review" / f"{stem}.png")
    atomic_bytes(root / "stone_review" / f"{stem}.json",
                 (json.dumps({"crop_boxes_xyxy_exclusive": boxes, "first_column": geometry,
                              "localized_kidneys": [box is not None for box in regions]})
                  + "\n").encode())


def _attempt(settings, root, item, source, options, text_model, sam):
    stem, target = Path(item.image).stem, item.category
    begin = perf_counter()
    with Image.open(settings.data / item.image) as source_image:
        rgb = np.asarray(source_image.convert("RGB"))
        gray = np.asarray(source_image.convert("L"))
    prompt = options["prompts"].get(target)
    prompts = KIDNEY_PROMPTS + ([prompt] if prompt else [])
    probabilities = text_model.predict_many(rgb, prompts)
    if probabilities.shape != (len(prompts), item.height, item.width) or not np.isfinite(probabilities).all():
        raise RuntimeError(f"{stem}: BiomedParse returned invalid probability maps.")
    kidneys = [p >= options["text_probability_threshold"] for p in probabilities[:2]]
    row = {"stem": stem, "image": item.image, "class": target, "split": item.split, "source": source,
           "confidence": "", "status": "no_proposal"}
    if target == "Stone":
        _stone_panel(root, stem, gray, kidneys)
        row.update(status="awaiting_visual_inspection", method="three contrast stretches and bilateral crops",
                   evidence="Review panels prepared; no polygon drawn.")
    else:
        threshold = options["recovery_existence_threshold"]
        row.update(method=f'BiomedParse v1 "{prompt}" + bilateral kidney prompts + SAM ViT-B',
                   confidence=f"{float(probabilities[2].max()):.6f}")
        roi = ndimage.binary_dilation(kidneys[0] | kidneys[1], iterations=options["kidney_dilation_pixels"])
        component = (probabilities[2] >= threshold) & roi
        labels, count = ndimage.label(component)
        if not count:
            row["evidence"] = "No above-threshold lesion candidate in the bilateral kidney region."
        else:
            area = np.bincount(labels[component], minlength=count+1)
            box = _bbox(labels == int(area.argmax()), pad=2)
            left, top, right, bottom = box
            raw, = sam.masks(rgb, [(left, top, right-1, bottom-1)])
            if not raw.any() or raw.mean() > options["max_mask_fraction"] or (raw & roi).sum() / raw.sum() < 0.85:
                row["evidence"] = "SAM mask was empty, too large, or insufficiently within the kidney region."
            else:
                try:
                    polygon = clean_polygon(raw, settings.tolerance)
                    output = item.artifact(root, "annotations", ".json")
                    write_proposal(output, item, settings.data, settings.labelme_version, [polygon])
                    final = polygon_mask(output, item)
                    final_box = _bbox(final)
                    write_png(item.artifact(root, "masks", ".png"), final)
                    row.update(status="ai_proposed", evidence=f"Box {final_box} in image x/y coordinates; "
                               f"raster area {np.count_nonzero(final)} px².")
                except ValueError as error:
                    item.artifact(root, "annotations", ".json").unlink(missing_ok=True)
                    row["evidence"] = str(error)
    return {**row, "seconds": f"{perf_counter()-begin:.3f}"}


def trace_visual_foci(settings: AnnotationSettings, root: Path, item: AnnotationItem,
                     clicks: list[list[float]]) -> list[list[tuple[float, float]]]:
    """Trace only individually selected visible foci, with a tight local bound."""
    stem = Path(item.image).stem
    metadata = json.loads((root / "stone_review" / f"{stem}.json").read_text(encoding="utf-8"))
    with Image.open(settings.data / item.image) as source:
        gray = np.asarray(source.convert("L"))
    polygons = []
    for side, display_x, display_y, *extent in clicks:
        radius = extent[0] if extent else 25
        if type(radius) is not int or not 3 <= radius <= 60 or len(extent) > 1:
            raise ValueError(f"{stem}: focus radius must be an integer from 3 to 60 pixels.")
        if side not in (0, 1, 2):
            raise ValueError(f"{stem}: select a focus in the full image or one of the enlarged kidney crops.")
        left, top, right, bottom = metadata["crop_boxes_xyxy_exclusive"][side] or (0, 0, item.width, item.height)
        crop = Image.new("L", (right - left, bottom - top))
        tile = ImageOps.contain(crop, (330, 300), Image.Resampling.NEAREST)
        x = left + int((display_x - (336 - tile.width) // 2) * crop.width / tile.width)
        y = top + int((display_y - 44 - 330 * side - (300 - tile.height) // 2) * crop.height / tile.height)
        if not (left <= x < right and top <= y < bottom):
            raise ValueError(f"{stem}: focus does not land on a bright pixel in the specified crop ({x}, {y}).")
        if int(gray[y, x]) < 135:
            ys, xs = np.where(gray[max(0, y-3):y+4, max(0, x-3):x+4] >= 135)
            xs, ys = xs + max(0, x-3), ys + max(0, y-3)
            distance = (xs-x)**2 + (ys-y)**2
            if not len(distance) or distance.min() > 9:
                raise ValueError(f"{stem}: focus does not land on a bright pixel near ({x}, {y}).")
            closest = int(distance.argmin())
            x, y = int(xs[closest]), int(ys[closest])
        x0, y0 = max(0, x-radius), max(0, y-radius)
        x1, y1 = min(item.width, x+radius+1), min(item.height, y+radius+1)
        region = gray[y0:y1, x0:x1]
        labels, _ = ndimage.label(region >= max(135, int(gray[y, x]) * 0.68),
                                 structure=np.ones((3, 3), dtype=bool))
        component = labels == labels[y-y0, x-x0]
        if component[0].any() or component[-1].any() or component[:, 0].any() or component[:, -1].any():
            raise ValueError(f"{stem}: selected focus is connected beyond its local boundary.")
        polygon = [(px+x0, py+y0) for px, py in clean_polygon(component, min(settings.tolerance, 0.75))]
        if polygon not in polygons:
            polygons.append(polygon)
    return polygons


def record_stone_inspections(settings: AnnotationSettings, root: Path, decisions: list[dict]) -> int:
    """Record explicit visual decisions, validating polygons before publishing masks."""
    log = root / "recovery_log.csv"
    rows = read_rows(log)
    by_stem = {row["stem"]: row for row in rows}
    cohort = {Path(row["image"]).stem: row for row in read_rows(settings.metadata / "annotation_set.csv")
              if row["class"] == "Stone"}
    if len({decision["stem"] for decision in decisions}) != len(decisions):
        raise ValueError("Each inspection requires a unique Stone stem.")
    changes = 0
    for decision in decisions:
        stem = decision["stem"]
        row = by_stem.get(stem)
        image = cohort.get(stem)
        evidence = decision["evidence"].strip()
        points = decision.get("polygon")
        confidence = decision["confidence"]
        if row is None or image is None or not evidence or confidence not in ("low", "moderate", "high"):
            raise ValueError(f"{stem}: inspection requires an evidence note and a confidence category.")
        if not (root / "stone_review" / f"{stem}.png").is_file():
            raise ValueError(f"{stem}: visual inspection panel is missing.")
        item = AnnotationItem(image["image"], "Stone", image["split"], image["group_id"], int(image["width"]),
                              int(image["height"]), image["split_sha256"], int(image["cohort_round"]))
        polygons = [points] if points else []
        if decision.get("focuses"):
            polygons = trace_visual_foci(settings, root, item, decision["focuses"])
        if polygons:
            spans = []
            for polygon in polygons:
                xs, ys = zip(*polygon)
                spans.append(f"{int(max(xs)-min(xs)+1)}x{int(max(ys)-min(ys)+1)} px at ({int(min(xs))},{int(min(ys))})")
            evidence += " Traced extent: " + "; ".join(spans) + "."
        values = {"status": "ai_proposed" if polygons else "no_proposal",
                  "method": "AI visual inspection of three contrast stretches and bilateral crops",
                  "evidence": evidence, "confidence": confidence}
        target = item.artifact(root, "annotations", ".json")
        mask = item.artifact(root, "masks", ".png")
        if row["status"] != "awaiting_visual_inspection":
            if any(row[key] != value for key, value in values.items()):
                raise ValueError(f"{stem}: a different visual decision is already recorded.")
            if polygons and read_geometry(target, item, "polygon").polygons != tuple(
                tuple(tuple(map(float, point)) for point in polygon) for polygon in polygons
            ):
                raise ValueError(f"{stem}: the recorded polygon differs.")
            continue
        if polygons:
            with staging_file(target) as temporary:
                # Place the validation copy in the same directory to keep its imagePath relative.
                write_proposal(temporary, item, settings.data, settings.labelme_version, polygons)
                raster = polygon_mask(temporary, item)
                for polygon in polygons:
                    lesion = Image.new("1", (item.width, item.height))
                    ImageDraw.Draw(lesion).polygon([tuple(point) for point in polygon], fill=1)
                    if np.count_nonzero(np.asarray(lesion)) < settings.stone_min_area_px2:
                        raise ValueError(f"{stem}: individual Stone polygon falls below the minimum area.")
                write_png(mask, raster)
                temporary.replace(target)
        elif target.exists() or mask.exists():
            raise ValueError(f"{stem}: no_proposal cannot coexist with a mask or polygon.")
        row.update(values)
        changes += 1
    if changes:
        write_csv(log, FIELDS, rows)
    return changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "model-root", "coverage", "retired-references", "output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--record-stone-inspections", type=Path,
                        help="Apply audited visual decisions after the proposal process has exited.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    settings = AnnotationSettings.load(args.config)
    options = yaml.safe_load(args.config.read_text(encoding="utf-8"))["auto_trial"]
    cutoff = options["recovery_existence_threshold"]
    if not 0 < cutoff < options["text_probability_threshold"]:
        raise ValueError("Second-pass existence threshold must be positive and below the first-pass threshold.")
    root = args.output.resolve()
    if not root.is_relative_to(settings.outputs):
        raise ValueError("Keep provisional masks in the output tree.")
    if args.record_stone_inspections:
        decisions = json.loads(args.record_stone_inspections.read_text(encoding="utf-8"))
        LOG.info("Recorded %d Stone visual decisions", record_stone_inspections(settings, root, decisions))
        return
    cohort = list(recovery_items(settings, args.coverage, args.retired_references))
    log = root / "recovery_log.csv"
    rows = read_rows(log) if log.exists() else []
    done = {row["image"] for row in rows}
    if len(done) != len(rows) or not done <= {item.image for item, _ in cohort}:
        raise ValueError("Saved recovery progress differs from the selected cohort.")
    record = {**model_record(), "cpu_adaptation": CPU_ADAPTATION,
              "sam_checkpoint_sha256": settings.checkpoint_sha256, "settings": options,
              "coverage_sha256": digest(args.coverage), "retired_references_sha256": digest(args.retired_references)}
    record_path = root / "run.json"
    if record_path.exists():
        if json.loads(record_path.read_text(encoding="utf-8")) != record:
            raise ValueError("Recovery resume parameters differ from the existing run.")
    else:
        atomic_bytes(record_path, (json.dumps(record, indent=2) + "\n").encode())
    if len(done) == len(cohort):
        return
    text = load_text_predictor(args.model_root / "BiomedParse", settings.checkpoint.parent / "biomedparse_v1.pt",
                               args.model_root / "clip_tokenizer", device="cpu")
    sam = SamBoxPredictor(replace(settings, device="cpu"))
    for item, source in cohort:
        if item.image in done:
            continue
        row = _attempt(settings, root, item, source, options, text, sam)
        rows.append(row)
        write_csv(log, FIELDS, rows)
        LOG.info("%d/%d %s %s (%s seconds)", len(rows), len(cohort), row["stem"], row["status"], row["seconds"])


if __name__ == "__main__":
    main()
