"""Analyze saved predictions, split membership and crop geometry."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from .annotation_data import read_rows
from .classification import KidneyImageDataset, _load_config
from .config import CLASSES
from .files import digest, write_csv
from .phase3_audit import _model_from_checkpoint
from .preprocessing import evaluation_transform


def file_index(row: dict) -> int:
    """Read the deterministic dataset index from the canonical file stem."""
    return int(Path(row["relative_path"]).stem.rsplit("_", 1)[1])


def metrics(cm: np.ndarray) -> np.ndarray:
    """Compute fixed four-class metrics from one or more confusion matrices."""
    diagonal = np.diagonal(cm, axis1=-2, axis2=-1)
    support = cm.sum(axis=-1)
    totals = support + cm.sum(axis=-2)
    recall = np.divide(diagonal, support, out=np.zeros_like(diagonal, dtype=float), where=support != 0)
    f1 = np.divide(2 * diagonal, totals, out=np.zeros_like(diagonal, dtype=float), where=totals != 0)
    accuracy = diagonal.sum(axis=-1) / cm.sum(axis=(-2, -1))
    return np.concatenate((accuracy[..., None], f1.mean(axis=-1)[..., None], recall), axis=-1)


def cluster_analysis(rows: list[dict], predictions: dict, methods: tuple[str, ...],
                     seed: int, samples: int) -> tuple[dict, list[dict]]:
    """Sample whole clusters with replacement and retain every member of each draw."""
    run_ids = {}
    previous = {}
    for row in sorted(rows, key=lambda r: (r["class"], r["split"], file_index(r))):
        key = row["class"], row["split"]
        index = file_index(row)
        last, first = previous.get(key, (-2, -2))
        first = first if index - last <= 1 else index
        previous[key] = index, first
        run_ids[row["relative_path"]] = f"{key[0]}:{key[1]}:{first}"
    result = {}
    assignments = []
    errors = [p for p, pred in predictions.items() if pred["true_label"] != pred["predicted_label"]]
    for method in methods:
        groups = defaultdict(list)
        for row in rows:
            path = row["relative_path"]
            group = row["group_id"] if method == "group_id" else run_ids[path]
            groups[group].append(path)
        group_by_path = {path: group for group, members in groups.items() for path in members}
        summary = {"clusters": len(groups), "size_distribution": dict(sorted(Counter(map(len, groups.values())).items()))}
        for path, group in group_by_path.items():
            assignments.append({"relative_path": path, "method": method, "cluster": group})
        if predictions:
            summary["all_error_clusters"] = len({group_by_path[path] for path in errors})
            summary["stone_error_clusters"] = len({group_by_path[path] for path in errors
                                                   if predictions[path]["true_label"] == "Stone"})
            confusion = np.zeros((len(groups), 4, 4), dtype=np.int64)
            for number, members in enumerate(groups.values()):
                for path in members:
                    pred = predictions[path]
                    confusion[number, CLASSES.index(pred["true_label"]), CLASSES.index(pred["predicted_label"])] += 1
            rng = np.random.default_rng(seed)
            draws = np.stack([confusion[rng.integers(len(groups), size=len(groups))].sum(axis=0)
                              for _ in range(samples)])
            intervals = np.quantile(metrics(draws), [.025, .975], axis=0).T
            summary["intervals_95"] = dict(zip(("accuracy", "macro_f1", *CLASSES), intervals.tolist()))
            summary["draws_without_class"] = dict(zip(CLASSES, (draws.sum(axis=2) == 0).sum(axis=0).tolist()))
        result[method] = summary
    return result, assignments


def crop_area_audit(metadata: Path, root: Path, sizes: tuple[int, ...]) -> None:
    """Measure retained area from integer resize dimensions, without decoding the CTs."""
    rows = []
    for size in sizes:
        for row in read_rows(metadata / "copy_manifest.csv"):
            w, h = int(row["width"]), int(row["height"])
            short, long = sorted((w, h))
            resize = size + 32
            fraction = 1 - size**2 / (resize * (resize * long // short))
            rows.append({"model_side": size, "relative_path": row["new_relative_path"], "class": row["class"],
                         "shape": "square" if w == h else "non-square", "discarded_fraction": fraction})
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["model_side"], row["class"], row["shape"]].append(row["discarded_fraction"])
    summary = []
    for (size, category, shape), values in sorted(buckets.items()):
        q = np.quantile(values, [0, .25, .5, .75, 1])
        summary.append(dict(model_side=size, category=category, shape=shape, count=len(values),
                            mean=np.mean(values), minimum=q[0], p25=q[1], median=q[2], p75=q[3], maximum=q[4]))
    write_csv(root / "crop_area_per_image.csv", rows[0].keys(), rows)
    write_csv(root / "crop_area_summary.csv", summary[0].keys(), summary)


def contact_sheet(data: Path, model_path: Path, errors: list[dict], lookup: dict,
                  predictions: dict, path: Path) -> None:
    """Show neighboring filenames with split and predictions where available."""
    train_val = {}
    for row in errors:
        for index in range(row["index"] - 5, row["index"] + 6):
            neighbor = lookup.get(("Stone", index))
            if neighbor and neighbor["retained"] and neighbor["split"] in ("train", "val"):
                train_val[neighbor["relative_path"]] = neighbor
    model, payload = _model_from_checkpoint(model_path, torch.device("cpu"))
    torch.set_num_threads(min(12, torch.get_num_threads()))
    dataset = KidneyImageDataset(data, list(train_val.values()), evaluation_transform(payload["preprocessing"]))
    labels = {p: r["predicted_label"] for p, r in predictions.items()}
    with torch.inference_mode():
        for images, _, paths in torch.utils.data.DataLoader(dataset, batch_size=32):
            labels.update(zip(paths, (CLASSES[i] for i in model(images).argmax(1).tolist())))
    width, height = 128, 143
    sheet = Image.new("RGB", (width * 11, 26 + height * len(errors)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 7), "128 px Stone errors and same-class filename neighbors | offsets -5 to +5 | red frame = error", fill="black")
    for y_index, row in enumerate(errors):
        for x_index, index in enumerate(range(row["index"] - 5, row["index"] + 6)):
            x, y = x_index * width, 26 + y_index * height
            neighbor = lookup.get(("Stone", index))
            if neighbor is None:
                draw.text((x + 5, y + 6), f"{index:05} | absent", fill="black")
                continue
            name = neighbor["relative_path"]
            with Image.open(data / name) as source:
                image = ImageOps.contain(ImageOps.exif_transpose(source).convert("RGB"), (122, 109))
            sheet.paste(image, (x + (width - image.width) // 2, y + 2))
            split = neighbor["split"] if neighbor["retained"] else f"{neighbor['split']} (excluded)"
            draw.text((x + 5, y + 111), f"{index:05} | {split}", fill="black")
            draw.text((x + 5, y + 124), labels.get(name, "prediction unavailable"), fill="black")
            if x_index == 5:
                draw.rectangle((x, y, x + width - 1, y + height - 1), outline="red", width=3)
    sheet.save(path)


def run(config: Path, checkpoint: Path, other_checkpoint: Path, *, clusters_only: bool = False) -> None:
    options, _, data, outputs = _load_config(config)
    metadata = data / "metadata"
    root = outputs / "reports" / "phase3_followup"
    root.mkdir(parents=True, exist_ok=True)
    rows = read_rows(metadata / "splits.csv")
    for row in rows:
        row["retained"] = row["exclusion_reason"] == "none" and row["is_duplicate_excluded"] == "false"
    lookup = {(r["class"], file_index(r)): r for r in rows}
    test = [r for r in rows if r["retained"] and r["split"] == "test"]
    predictions = {}
    results = {}
    settings = options["classification"]["shortcut_audit"]
    for model_path in (checkpoint, other_checkpoint):
        current = {}
        prediction_file = model_path.parent / "test_predictions.csv"
        test_metrics = json.loads((model_path.parent / "test_metrics.json").read_text())
        if test_metrics["split_sha256"] != digest(metadata / "splits.csv"):
            raise ValueError("Saved test metrics refer to a different split.")
        if prediction_file.is_file():
            current = {r["relative_path"]: r for r in read_rows(prediction_file)}
            checkpoint_hash = digest(model_path)
            if set(current) != {r["relative_path"] for r in test} or any(
                current[r["relative_path"]]["checkpoint_sha256"] != checkpoint_hash
                or current[r["relative_path"]]["true_label"] != r["class"] for r in test
            ):
                raise ValueError("Saved predictions do not match the frozen test split and checkpoint.")
        clusters, assignments = cluster_analysis(test, current, ("group_id", "consecutive_index"),
                                                  settings["bootstrap_seed"], settings["bootstrap_samples"])
        result = {"clusters": clusters, "prediction_file_available": bool(current),
                  "stone_errors": sum(test_metrics["confusion_matrix"][3][:3]),
                  "total_errors": sum(n for i, row in enumerate(test_metrics["confusion_matrix"])
                                      for j, n in enumerate(row) if i != j)}
        old_intervals = model_path.parent / "bootstrap_intervals.json"
        if old_intervals.is_file():
            result["image_level_95"] = json.loads(old_intervals.read_text())["confidence_interval_95"]
        else:
            # A multinomial draw over confusion cells is equivalent to drawing
            # individual images with replacement for these count-only metrics.
            cm = np.asarray(test_metrics["confusion_matrix"], dtype=np.int64)
            rng = np.random.default_rng(settings["bootstrap_seed"])
            draws = rng.multinomial(int(cm.sum()), cm.ravel() / cm.sum(),
                                    size=settings["bootstrap_samples"]).reshape(-1, 4, 4)
            intervals = np.quantile(metrics(draws), [.025, .975], axis=0).T.tolist()
            result["image_level_95"] = {"accuracy": intervals[0], "macro_f1": intervals[1],
                                        "recall": dict(zip(CLASSES, intervals[2:]))}
            result["image_level_source"] = "multinomial from the saved confusion matrix"
        results[model_path.parent.name] = result
        if model_path == checkpoint:
            predictions = current
            if not clusters_only:
                write_csv(root / "test_cluster_membership.csv", assignments[0].keys(), assignments)
    if clusters_only:
        report_path = root / "cluster_analysis.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        report.update(seed=settings["bootstrap_seed"], resamples=settings["bootstrap_samples"],
                      test_images=len(test), models=results)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return
    records = []
    errors = []
    for row in test:
        name, category, index = row["relative_path"], row["class"], file_index(row)
        count = Counter()
        for i in range(index - 5, index + 6):
            if i == index or (category, i) not in lookup:
                continue
            neighbor = lookup[category, i]
            count[neighbor["split"] if neighbor["retained"] else "excluded"] += 1
        record = {"relative_path": name, "class": category, "index": index,
                  **{key: count[key] for key in ("train", "val", "test", "excluded")}}
        records.append(record)
        if category == "Stone" and name in predictions and predictions[name]["predicted_label"] != "Stone":
            errors.append(record)
    histograms = {key: dict(sorted(Counter(row[key] for row in records).items()))
                  for key in ("train", "val", "test", "excluded")}
    histogram_rows = [{"neighbors": n, **{k: h.get(n, 0) for k, h in histograms.items()}} for n in range(11)]
    write_csv(root / "neighbors_per_test_image.csv", records[0].keys(), records)
    write_csv(root / "neighbor_distributions.csv", histogram_rows[0].keys(), histogram_rows)
    if errors:
        write_csv(root / "stone_error_neighbors.csv", errors[0].keys(), errors)
        figures = outputs / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        contact_sheet(data, checkpoint, errors, lookup, predictions, figures / "stone_error_contact_sheet.png")
    crop_area_audit(metadata, root, (128, 192))
    report = {"seed": settings["bootstrap_seed"], "resamples": settings["bootstrap_samples"],
              "test_images": len(records), "neighbors": histograms, "models": results}
    (root / "cluster_analysis.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--other-checkpoint", required=True, type=Path)
    parser.add_argument("--clusters-only", action="store_true", help="Refresh cluster results without regenerating figures")
    args = parser.parse_args()
    run(args.config, args.checkpoint, args.other_checkpoint, clusters_only=args.clusters_only)
