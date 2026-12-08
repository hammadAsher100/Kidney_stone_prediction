"""Prepare a training-only cohort and isolate non-expert proposal review."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import date
from hashlib import sha256
import json
import logging
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps, PngImagePlugin
from scipy import ndimage

from .annotation_data import ABNORMAL, AnnotationItem, AnnotationSettings, load_cohorts, read_rows
from .annotation_geometry import Box, COLORS, clean_polygon, polygon_mask, write_png, write_proposal
from .annotation_proposal import BoxPredictor, _polygon_measurements, _threshold_box_mask
from .files import atomic_bytes, staging_file, write_csv

LOG = logging.getLogger(__name__)
TRIAL_COLUMNS = ("stem", "relative_path", "class", "split", "seed")
VERDICT_COLUMNS = ("stem", "verdict", "reviewer", "note", "date")
RECORDED_COLUMNS = (*VERDICT_COLUMNS, "method", "target", "status", "review_note")
RESULT_COLUMNS = ("stem", "class", "method", "target", "prompt", "proposal_tool", "status", "seconds",
                  "area_fraction", "outside_kidney_fraction", "bone_bright_overlap_fraction", "flags",
                  "failure", "overlay")
TextMask = Callable[[np.ndarray, str], np.ndarray]
METHODS = {"M1": ("Cyst", "Tumor"), "M2": ABNORMAL, "M3": ("Stone",)}
VERDICTS = {"ok", "redo", "not_lesion"}


def trial_root(settings: AnnotationSettings) -> Path:
    root = settings.outputs / "auto_trial"
    if root.resolve() != root:
        raise ValueError("The auto-trial directory must not be redirected.")
    return root


def prepare_auto_trial(settings: AnnotationSettings, count: int = 10) -> list[AnnotationItem]:
    """Freeze a seeded, stratified trial without opening images, masks, or annotations."""
    cohort, references = load_cohorts(settings)
    protected = {item.image for item in references}
    rng = random.Random(settings.seed)
    selected = []
    for category in ABNORMAL:
        candidates = sorted((item for item in cohort if item.split == "train" and item.category == category
                             and item.image not in protected), key=lambda item: item.image)
        if len(candidates) < count:
            raise ValueError(f"{category}: need {count} eligible TRAIN cohort rows, found {len(candidates)}.")
        selected.extend(sorted(rng.sample(candidates, count), key=lambda item: item.image))
    rows = [{"stem": Path(item.image).stem, "relative_path": item.image, "class": item.category,
             "split": item.split, "seed": str(settings.seed)} for item in selected]
    target = trial_root(settings) / "trial_set.csv"
    if target.exists():
        if read_rows(target) != rows:
            raise ValueError("The existing auto trial has a different frozen cohort or seed.")
    else:
        write_csv(target, TRIAL_COLUMNS, rows)
    LOG.info("Frozen automatic trial: %d TRAIN rows per lesion class, seed %d.", count, settings.seed)
    return selected


def _result_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not relative or not path.is_relative_to(root.resolve()):
        raise ValueError("Trial artifact must be inside outputs/auto_trial/.")
    return path


def _png_sheet(path: Path, rows: Sequence[dict[str, str]], root: Path) -> None:
    """Keep rendered panel order inspectable in the PNG metadata."""
    sheet = Image.new("RGB", (5 * 285, ((len(rows) + 4) // 5) * 255), "#20252b")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        x, y = (index % 5) * 285, (index // 5) * 255
        if row["overlay"]:
            with Image.open(_result_path(root, row["overlay"])) as source:
                tile = ImageOps.contain(source.convert("RGB"), (275, 174))
            sheet.paste(tile, (x + (285 - tile.width) // 2, y + 78))
        draw.text((x + 5, y + 5), f'{row["stem"]} | {row["class"]} | {row["method"]} -> {row["target"]}',
                  fill="white")
        draw.text((x + 5, y + 21), row["flags"].replace(";", "\n") or row["status"], fill="white")
    info = PngImagePlugin.PngInfo()
    info.add_text("trial_stems", json.dumps([row["stem"] for row in rows]))
    with staging_file(path) as temporary:
        sheet.save(temporary, format="PNG", pnginfo=info)
        temporary.replace(path)


def review_sheet(root: Path, stems: Sequence[str], method: str, target: str) -> Path:
    """Create immutable review pages and an editable verdict sheet for one method and target."""
    if target not in METHODS.get(method, ()) or not stems or len(set(stems)) != len(stems):
        raise ValueError("Select a valid method/target and a nonempty list of distinct stems.")
    rows = {row["stem"]: row for row in read_rows(root / "trial_log.csv")
            if (row["method"], row["target"]) == (method, target)}
    missing = set(stems) - rows.keys()
    if missing:
        raise ValueError("No trial result for: " + ", ".join(sorted(missing)))
    selected = [rows[stem] for stem in stems]
    key = sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()[:16]
    directory = root / "review_sheets" / key
    for offset in range(0, len(selected), 20):
        png = directory / f"sheet_{offset // 20 + 1:02d}.png"
        if not png.exists():
            _png_sheet(png, selected[offset:offset + 20], root)
    index = directory / "items.csv"
    if not index.exists():
        write_csv(index, RESULT_COLUMNS, selected)
    template = directory / "sheet_review.csv"
    if not template.exists():
        write_csv(template, VERDICT_COLUMNS, [{**dict.fromkeys(VERDICT_COLUMNS, ""), "stem": stem}
                                               for stem in stems])
    return template


def record_trial_reviews(root: Path, sheet: Path) -> int:
    """Append visual verdicts in the trial tree, separate from the approval ledger."""
    sheet = sheet.resolve()
    if sheet.name != "sheet_review.csv" or not sheet.is_relative_to((root / "review_sheets").resolve()):
        raise ValueError("Use a generated auto-trial sheet_review.csv.")
    index = {row["stem"]: row for row in read_rows(sheet.parent / "items.csv")}
    rows = read_rows(sheet)
    if {row["stem"] for row in rows} != set(index) or len(rows) != len(index):
        raise ValueError("The review rows must match the generated sheet stems exactly.")
    destination = root / "visual_reviews.csv"
    existing = read_rows(destination) if destination.exists() else []
    added = []
    for row in rows:
        stem = row["stem"]
        if not any(row.get(key, "").strip() for key in VERDICT_COLUMNS[1:]):
            continue
        if row.get("verdict") not in VERDICTS or not row.get("reviewer", "").strip():
            raise ValueError(f"{stem}: require ok/redo/not_lesion and a reviewer name.")
        try:
            if date.fromisoformat(row.get("date", "")).isoformat() != row["date"]:
                raise ValueError()
        except ValueError as error:
            raise ValueError(f"{stem}: use a review date in YYYY-MM-DD format.") from error
        event = {**{key: row[key] for key in VERDICT_COLUMNS}, "method": index[stem]["method"],
                 "target": index[stem]["target"], "status": "visually_reviewed",
                 "review_note": "non-expert visual review"}
        if event not in existing:
            added.append(event)
    if added:
        write_csv(destination, RECORDED_COLUMNS, [*existing, *added])
    return len(added)


def _text_region(text_mask: TextMask, rgb: np.ndarray, prompt: str, cutoff: float) -> np.ndarray:
    probabilities = np.asarray(text_mask(rgb, prompt))
    if (probabilities.shape != rgb.shape[:2] or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))):
        raise ValueError("Text model must return finite original-size probabilities in [0, 1].")
    return probabilities > cutoff


def _candidate_box(gray: np.ndarray, roi: np.ndarray, target: str, options: dict) -> Box | None:
    """Find a single compact high/low intensity candidate inside the kidney region."""
    import cv2

    if not roi.any():
        return None
    stone = target == "Stone"
    limit = np.percentile(gray[roi], options["stone_percentile" if stone else "cyst_percentile"])
    extreme = roi & ((gray >= limit) if stone else (gray <= limit))
    if np.ptp(gray[roi]) == 0:
        return None
    _, ids, stats, _ = cv2.connectedComponentsWithStats(extreme.astype(np.uint8), connectivity=8)
    max_area = int(roi.sum()) * options["candidate_max_roi_fraction"]
    candidates = []
    for index, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if area < options["candidate_min_pixels"] or area > max_area:
            continue
        if min(width, height) < 2 or min(width, height) / max(width, height) < options["minimum_axis_ratio"]:
            continue
        component = ids[y:y + height, x:x + width] == index
        contours, _ = cv2.findContours(component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        contour_area = cv2.contourArea(contour)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        perimeter = cv2.arcLength(contour, True)
        if stone:
            if not perimeter or 4 * np.pi * contour_area / perimeter**2 < options["stone_min_circularity"]:
                continue
        elif not hull_area or contour_area / hull_area < .85:
            continue
        intensity = float(gray[y:y + height, x:x + width][component].mean())
        candidates.append((intensity if stone else -intensity, int(area),
                           tuple(map(float, (x, y, x + width - 1, y + height - 1)))))
    return max(candidates)[2] if candidates else None


def _save_proposal(settings: AnnotationSettings, root: Path, item: AnnotationItem, target: str, method: str,
                   raw_mask: np.ndarray, rgb: np.ndarray, kidney: np.ndarray,
                   bone_proxy: np.ndarray, options: dict) -> tuple[np.ndarray, dict, list[str]]:
    """Measure and rasterize the exact LabelMe polygon used for visual review."""
    suitable = replace(item, category=target)
    stem = Path(item.image).stem
    directory = Path(method) / target
    annotations = root / "polygons" / directory / f"{stem}.json"
    output = root / "masks" / directory / f"{stem}.png"
    if raw_mask.shape != rgb.shape[:2]:
        raise ValueError("Proposer mask does not match the original image.")
    polygon = clean_polygon(raw_mask, settings.tolerance)
    area, _ = _polygon_measurements(rgb[:, :, 0], polygon)
    write_proposal(annotations, suitable, settings.data, settings.labelme_version, [polygon])
    raster = polygon_mask(annotations, suitable)
    write_png(output, raster)
    active = raster != 0
    inside_count = int(active.sum())
    area_fraction = inside_count / active.size
    outside = float((active & ~kidney).sum() / inside_count) if kidney.any() else None
    overlap = float((active & bone_proxy).sum() / inside_count) if kidney.any() else None
    fields = {"area_fraction": area_fraction, "outside_kidney_fraction": outside,
              "bone_bright_overlap_fraction": overlap}
    flags = []
    if area_fraction > options["max_mask_fraction"]:
        flags.append("large_area_fraction")
    if outside is None:
        flags.append("kidney_region_unavailable")
    elif outside > 0:
        flags.append("outside_kidney")
    if overlap is not None and overlap > 0:
        flags.append("bone_bright_proxy_overlap")
    if target == "Stone" and area < settings.stone_min_area_px2:
        flags.append("below_stone_min_area")
    return active, fields, flags


def _run_image(settings: AnnotationSettings, root: Path, item: AnnotationItem, text_model: TextMask,
               box_model: BoxPredictor, box_tool: str, supported_prompts: set[str], options: dict) -> list[dict]:
    """Sweep the same targets on every input. Cohort labels are added only to audit rows."""
    with Image.open(settings.data / item.image) as source:
        image = source.convert("RGB")
        gray = np.array(source.convert("L"))
    if image.size != (item.width, item.height):
        raise ValueError("Image does not match the frozen cohort dimensions.")
    rgb = np.array(image)
    cutoff = options["text_probability_threshold"]
    kidney_prompt = options["kidney_prompt"]
    started = perf_counter()
    shared_text = {}
    predict_many = getattr(text_model, "predict_many", None)
    if callable(predict_many):
        prompts = list(dict.fromkeys([kidney_prompt, *(options["prompts"][target] for target in METHODS["M1"])]))
        try:
            probabilities = np.asarray(predict_many(rgb, prompts))
            if probabilities.shape != (len(prompts), *rgb.shape[:2]):
                raise ValueError("Joint text inference returned an unexpected mask shape.")
            shared_text = dict(zip(prompts, probabilities))
        except (OSError, RuntimeError, ValueError) as error:
            LOG.warning("Joint text inference failed; retrying with the same model and separate prompts: %s", error)

    def text_region(prompt: str) -> np.ndarray:
        if prompt not in shared_text:
            shared_text[prompt] = text_model(rgb, prompt)
        return _text_region(lambda _image, key: shared_text[key], rgb, prompt, cutoff)

    kidney_failure = ""
    try:
        kidney = text_region(kidney_prompt)
    except (OSError, RuntimeError, ValueError) as error:
        kidney = np.zeros(gray.shape, dtype=bool)
        kidney_failure = f"kidney prompt failed: {error}"
    roi = ndimage.binary_dilation(kidney, iterations=options["kidney_dilation_pixels"])
    # JPEG intensities do not identify bone tissue; this is only an exterior brightness proxy.
    cutoff_proxy = np.percentile(gray[gray > 0], options["bone_bright_percentile"]) if np.any(gray > 0) else 255
    bone_proxy = (~roi) & (gray >= cutoff_proxy) & (gray > 0)
    kidney_seconds = perf_counter() - started
    boxes, box_seconds, refined = {}, {}, {}
    refinement_failure = ""
    refinement_seconds = 0.0
    if kidney.any():
        for target in ("Cyst", "Stone"):
            box_start = perf_counter()
            box = _candidate_box(gray, roi, target, options)
            if box is not None:
                boxes[target] = box
            box_seconds[target] = perf_counter() - box_start
        if boxes:
            refinement_start = perf_counter()
            try:
                masks = box_model.masks(rgb, list(boxes.values()))
                refined = dict(zip(boxes, masks, strict=True))
            except (OSError, RuntimeError, ValueError) as error:
                refinement_failure = str(error)
            refinement_seconds = perf_counter() - refinement_start
    records = []
    for method, targets in METHODS.items():
        for target in targets:
            start = perf_counter()
            active = np.zeros(gray.shape, dtype=bool)
            flags = []
            failure = ""
            fields = {}
            prompt = options["prompts"].get(target, "")
            description = prompt if method == "M1" else kidney_prompt
            if method == "M2" and target == "Tumor":
                description = json.dumps([kidney_prompt, prompt])
            tool = {"M1": "BiomedParse v1", "M2": f"BiomedParse v1 + heuristics + {box_tool}",
                    "M3": "BiomedParse v1 + threshold-in-box"}[method]
            try:
                if method == "M1":
                    if prompt not in supported_prompts:
                        raise ValueError("M1 requires a published CT prompt.")
                    raw = text_region(prompt)
                elif method == "M2" and target == "Tumor":
                    if prompt not in supported_prompts:
                        raise ValueError("Tumor prompt is not in the published CT list.")
                    raw = text_region(prompt)
                else:
                    if kidney_failure or not kidney.any():
                        raise ValueError(kidney_failure or "Kidney prompt produced no region.")
                    box = boxes.get(target)
                    if box is None:
                        raise ValueError("No compact candidate box.")
                    if method == "M2":
                        if refinement_failure:
                            raise ValueError(refinement_failure)
                        raw = refined[target]
                    else:
                        result = _threshold_box_mask(gray, box, settings.stone_box_pad)
                        if result is None:
                            raise ValueError("Threshold-in-box returned no component.")
                        raw, _ = result
                raw = np.asarray(raw, dtype=bool)
                if not raw.any():
                    raise ValueError("Method returned an empty mask.")
                if target == "Stone" and np.count_nonzero(raw) < settings.stone_min_area_px2:
                    flags.append("below_stone_min_area")
                active, fields, qc = _save_proposal(settings, root, item, target, method, raw, rgb,
                                                     kidney, bone_proxy, options)
                flags.extend(qc)
            except (OSError, RuntimeError, ValueError) as error:
                failure = str(error)
            elapsed = perf_counter() - start + kidney_seconds
            if method in ("M2", "M3"):
                elapsed += box_seconds.get(target, 0)
            if method == "M2" and target in boxes:
                elapsed += refinement_seconds
            highlighted = rgb.copy()
            highlighted[active] = np.rint(.55 * highlighted[active] + .45 * np.asarray(COLORS[target])).astype(np.uint8)
            stem = Path(item.image).stem
            relative = Path("overlays") / method / target / f"{stem}.png"
            write_png(root / relative, highlighted)
            records.append({"stem": stem, "class": item.category, "method": method, "target": target,
                            "prompt": description, "proposal_tool": tool,
                            "status": "not_proposed" if failure else "ai_proposed", "seconds": elapsed,
                            **fields, "flags": ";".join(dict.fromkeys(flags)),
                            "failure": failure, "overlay": relative.as_posix()})
    return records


def _summarize(root: Path, rows: list[dict]) -> None:
    """Use class labels after inference to report yield for the matching target."""
    metrics = []
    for target in ABNORMAL:
        for method, targets in METHODS.items():
            if target not in targets:
                continue
            cases = [row for row in rows if row["class"] == row["target"] == target and row["method"] == method]
            if not cases:
                continue
            successes = sum(row["status"] == "ai_proposed" for row in cases)
            flags = Counter(flag for row in cases for flag in row["flags"].split(";") if flag)
            failures = Counter(row["failure"] for row in cases if row["failure"])
            times = [float(row["seconds"]) for row in cases if row["seconds"] != ""]
            metrics.append({"class": target, "method": method, "attempted": len(cases), "proposals": successes,
                            "proposal_share": successes / len(cases),
                            "mean_seconds_per_image": mean(times) if times else "", "timed_images": len(times),
                            "flags": json.dumps(flags, sort_keys=True), "failures": json.dumps(failures, sort_keys=True)})
    if metrics:
        write_csv(root / "trial_summary.csv", metrics[0], metrics)


def run_trial(settings: AnnotationSettings, text_model: TextMask, box_model: BoxPredictor,
              box_tool: str, supported_prompts: set[str], options: dict, *, count: int = 10,
              provenance: dict | None = None) -> None:
    """Execute only with explicitly provided local model adapters. Never touch the approval ledger."""
    items = prepare_auto_trial(settings, count)
    run_trial_images(settings, items, text_model, box_model, box_tool, supported_prompts, options, provenance)


def run_trial_images(settings: AnnotationSettings, items: Sequence[AnnotationItem], text_model: TextMask,
                     box_model: BoxPredictor, box_tool: str, supported_prompts: set[str], options: dict,
                     provenance: dict | None, *, allow_heldout_proposals: bool = False) -> None:
    """Share the same runner with the frozen image-only GPU handoff."""
    splits = {"train", "val", "test"} if allow_heldout_proposals else {"train"}
    if not items or any(item.split not in splits or item.category not in ABNORMAL for item in items):
        raise ValueError("The automatic trial requires eligible abnormal images from permitted splits.")
    root = trial_root(settings)
    target = root / "trial_log.csv"
    if target.exists():
        LOG.info("Keeping the existing auto trial unchanged: %s", target)
    else:
        if provenance is not None:
            run_record = {"model": provenance, "sam_checkpoint_sha256": settings.checkpoint_sha256,
                          "sam_checkpoint_licence": "Apache-2.0", "seed": settings.seed,
                          "images": len(items), "prompts_and_qc": options,
                          "method_timing": "Includes shared text and box inference where applicable; times are not additive."}
            record_path = root / "run.json"
            if record_path.exists() and json.loads(record_path.read_text(encoding="utf-8")) != run_record:
                raise ValueError("Cannot resume automatic proposals with different inputs or settings.")
            if not record_path.exists():
                atomic_bytes(record_path, (json.dumps(run_record, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        progress = root / "trial_progress.csv"
        rows = read_rows(progress) if progress.exists() else []
        by_stem = Counter(row["stem"] for row in rows)
        allowed_stems = {Path(item.image).stem for item in items}
        expected = sum(map(len, METHODS.values()))
        if any(stem not in allowed_stems or count != expected for stem, count in by_stem.items()):
            raise ValueError("The partial proposal log has invalid image membership or incomplete rows.")
        for item in items:
            stem = Path(item.image).stem
            if stem in by_stem:
                continue
            started = perf_counter()
            try:
                rows.extend(_run_image(settings, root, item, text_model, box_model,
                                       box_tool, supported_prompts, options))
            except (OSError, ValueError) as error:
                for method, targets in METHODS.items():
                    for target_name in targets:
                        rows.append({"stem": stem, "class": item.category, "method": method,
                                     "target": target_name, "status": "not_proposed", "seconds": "",
                                     "flags": "input_unavailable", "failure": str(error), "overlay": ""})
            LOG.info("Finished %s in %.1f seconds (%d/%d images).", stem, perf_counter() - started,
                     len(rows) // expected, len(items))
            write_csv(progress, RESULT_COLUMNS, rows)
        _summarize(root, rows)
        write_csv(target, RESULT_COLUMNS, rows)
    for method, targets in METHODS.items():
        for target_name in targets:
            review_sheet(root, [Path(item.image).stem for item in items], method, target_name)
