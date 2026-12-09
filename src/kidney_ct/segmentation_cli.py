"""Keep real segmentation behind approval gates and isolate synthetic runs."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import logging
import math
from pathlib import Path
import subprocess
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image
import torch
import yaml

from .annotation_data import (
    MASK_DISCLOSURE, AnnotationItem, AnnotationSettings, REVIEW_COLUMNS, load_cohorts, load_ledger, read_rows,
    train_on_unreviewed_masks,
)
from .annotation_geometry import write_png
from .annotation_validation import annotation_gate
from .classification import claim_final_lock, _seed_everything
from .config import CLASSES
from .files import atomic_bytes, digest
from .inference import Classifier, load_classifier, load_unet
from .phase1 import _json, _run_lock
from .segmentation import SegmentationDataset, UNet, mask_loss, preprocessing, train_model
from .segmentation_artifacts import refuse_partial
from .segmentation_eval import evaluate

LOG = logging.getLogger(__name__)
ORIGINAL_DECISION_RULES_COMMIT = "c9feede34bfab3ac5bee53fcc279d9416b76c848"
AMENDED_DECISION_RULES_COMMIT = "a4aa3a802f3d32ac83cbecfea054626911d0014a"
DEFAULTS = {
    "image_size": 512, "padding_value": 0, "train_crop_size": 256, "lesion_crop_prob": .7,
    "base_channels": 16, "batch_size": 4, "epochs": 30, "warmup_epochs": 2, "patience": 7,
    "learning_rate": .001, "weight_decay": .0001, "gradient_clip": 1.,
    "class_weight_min": .2, "class_weight_max": 10., "cpu_threads": 4, "device": "auto",
    "pretrained_encoder": False, "epoch_samples": None, "training_budget_seconds": None,
}
MARKER = "SYNTHETIC_"


def add_arguments(phases: argparse._SubParsersAction) -> None:
    for name, help_ in (
        ("train_segmentation", "Train U-Net after the annotation approval gate"),
        ("evaluate_segmentation", "Evaluate an immutable checkpoint after the final annotation gate"),
        ("segmentation_cpu_timing", "Estimate epoch time from random CPU tensors"),
        ("segmentation_overfit", "Assert one-batch synthetic segmentation learnability"),
        ("segmentation_ablation", "Compare width and loss weighting on one synthetic batch"),
    ):
        cmd = phases.add_parser(name, help=help_)
        cmd.add_argument("--config", type=Path, required=True)
        if name != "segmentation_cpu_timing":
            cmd.add_argument("--synthetic", action="store_true", help="Use isolated generated fixtures under outputs/smoke")
        if name == "train_segmentation":
            cmd.add_argument("--partial", action="store_true", help="Use approved train/val subsets for development")
            cmd.add_argument("--resume", type=Path, help="Resume the original run from its last.ckpt")
        if name == "evaluate_segmentation":
            cmd.add_argument("--checkpoint", type=Path, required=True)
            cmd.add_argument("--final", action="store_true", required=True)
            cmd.add_argument("--force", action="store_true")
        if name in {"segmentation_cpu_timing", "segmentation_overfit", "segmentation_ablation"}:
            cmd.add_argument("--steps", type=int, default=8 if name == "segmentation_cpu_timing" else 300)
        if name == "segmentation_ablation":
            cmd.add_argument("--arms", nargs="+", choices=list("abcde"), default=list("abcd"))
            cmd.add_argument("--random-crops", action="store_true", help="Use the production crop sampler without augmentation")
        if name == "segmentation_overfit":
            cmd.add_argument("--legacy-width-check", action="store_true",
                             help="Use the first synthetic setup, changing only U-Net width from 4 to 16")


def _options(doc: dict, synthetic: bool) -> tuple[dict, float]:
    options = {**DEFAULTS, **{k: v for k, v in doc["segmentation"].items() if k in DEFAULTS}}
    if synthetic:
        options.update(image_size=64, train_crop_size=32, base_channels=4, epochs=3,
                       warmup_epochs=1, pretrained_encoder=False, device="cpu",
                       epoch_samples=None, training_budget_seconds=None)
        options.update(doc["segmentation"].get("synthetic", {}))
        if options["device"] != "cpu" or options["pretrained_encoder"] is not False:
            raise ValueError("--synthetic requires CPU and scratch weights.")
    fraction = (doc["annotation"].get("normal_fraction", .2) if options["epoch_samples"] is not None
                else doc["annotation"].get("normal_max_fraction", .25))
    if (type(options["image_size"]) is not int or
            (not synthetic and options["image_size"] not in (256, 384, 512)) or
            options["image_size"] < 32 or options["image_size"] % 32 or
            type(options["train_crop_size"]) is not int or options["train_crop_size"] % 32 or
            not 32 <= options["train_crop_size"] <= options["image_size"] or
            not 0 <= options["lesion_crop_prob"] <= 1 or not 0 <= fraction < 1 or
            any(type(options[key]) is not int or options[key] < 1
                for key in ("base_channels", "epochs", "batch_size", "patience", "cpu_threads")) or
            type(options["warmup_epochs"]) is not int or options["warmup_epochs"] < 0 or
            not 0 < options["class_weight_min"] <= options["class_weight_max"] or
            not 0 < options["learning_rate"] or not 0 < options["gradient_clip"] or
            options["device"] not in ("auto", "cpu", "cuda", "mps") or
            (options["epoch_samples"] is not None and
             (type(options["epoch_samples"]) is not int or options["epoch_samples"] < 3)) or
            (options["training_budget_seconds"] is not None and
             not 5 < options["training_budget_seconds"] <= 10800) or
            type(options["pretrained_encoder"]) is not bool):
        raise ValueError("Invalid segmentation options or annotation.normal_max_fraction.")
    return options, float(fraction)


def _smoke_root(settings: AnnotationSettings) -> Path:
    """Reject paths that could route generated data into the real dataset, including links."""
    root = settings.outputs / "smoke"
    prohibited = (settings.data, (settings.workspace / "project_data").resolve())
    reserved = {"figures", "models", "reports"}
    if (root.resolve() != root or any(part.casefold() in reserved for part in settings.outputs.relative_to(
            settings.workspace, walk_up=True).parts)
            or any(root.is_relative_to(path) or path.is_relative_to(root) for path in prohibited)):
        raise ValueError("--synthetic refuses to access project_data/ or a redirected smoke directory.")
    return root


def _inside(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    if resolved != path or not resolved.is_relative_to(root):
        raise ValueError(f"--synthetic refuses redirected paths outside the isolated smoke artifacts: {path}")
    return resolved


def _fixtures(directory: Path, seed: int, splits: set[str]) -> list[tuple[AnnotationItem, Path]]:
    """Generate deterministic, non-square CT-like phantoms and known raster masks."""
    results = []
    for offset, (split, n) in enumerate((("train", 8), ("val", 2), ("test", 2))):
        if split not in splits:
            continue
        rng = np.random.default_rng(np.random.SeedSequence([seed, offset]))
        for label, category in enumerate(CLASSES):
            for i in range(n):
                stem = f"{category.lower()}_{MARKER}{split}_{i:05d}"
                image = f"images/{category}/{stem}.png"
                width, height = 80, 60
                y, x = np.ogrid[:height, :width]
                body = ((x - 40) / 33)**2 + ((y - 30) / 26)**2 < 1
                intensity = rng.normal(9, 2, (height, width)) + body * 105
                cx, cy = rng.integers(24, 57), rng.integers(21, 39)
                if label == 1:
                    lesion = ((x - cx) / 9)**2 + ((y - cy) / 6)**2 <= 1
                    intensity[lesion] = 45
                elif label == 2:
                    lesion = (((x - cx) / 7)**2 + ((y - cy) / 8)**2 <= 1) | (
                        (x - cx - 6)**2 + (y - cy + 4)**2 <= 25)
                    intensity[lesion] = 170
                elif label == 3:
                    lesion = (x - cx)**2 + (y - cy)**2 <= (2 + i % 2)**2
                    intensity[lesion] = 245
                else:
                    lesion = np.zeros((height, width), dtype=bool)
                target = f"truth/{category}/{stem}.png"
                write_png(_inside(directory / image, directory), intensity.clip(0, 255).astype(np.uint8))
                write_png(_inside(directory / target, directory), lesion.astype(np.uint8) * label)
                item = AnnotationItem(image, category, split, stem, width, height, "SYNTHETIC")
                results.append((item, directory / target))
    return results


def _synthetic_classifier() -> Classifier:
    class IntensityClassifier(torch.nn.Module):
        def forward(self, images: torch.Tensor) -> torch.Tensor:
            high = images.amax(dim=(1, 2, 3))
            # A deterministic fixture for exercising the classifier/segmenter comparison.
            return -8 * (high[:, None] - images.new_tensor([.05, .13, .38, .93])).abs()

    return Classifier(IntensityClassifier(), {
        "spatial_transform": "letterbox", "interpolation": "bilinear", "image_size": 64,
        "padding_value": 0, "mean": [.5] * 3, "std": [.5] * 3,
    }, "SYNTHETIC intensity fixture")


def _plot_history(run: Path, checkpoint: Path, marker: str) -> None:
    from matplotlib.figure import Figure
    from .annotation_data import read_rows

    rows = read_rows(run / f"{marker}history.csv")
    figure = Figure(figsize=(9, 4), layout="constrained")
    for ax, metric in zip(figure.subplots(1, 2), ("loss", "mean_dice")):
        for split in ("train", "val"):
            ax.plot([int(r["epoch"]) for r in rows], [float(r[f"{split}_{metric}"]) for r in rows], label=split)
        ax.set(xlabel="Epoch", ylabel=metric.replace("_", " ").title(),
               title=f"{marker.replace('_', ' ')}{metric.replace('_', ' ').title()}")
        ax.legend()
    figure.suptitle(f"{marker.replace('_', ' ')}U-Net training")
    figure.savefig(checkpoint.parent / f"{marker}learning_curves.png", dpi=150)


def _timing(settings: AnnotationSettings, options: dict, fraction: float, steps: int, seed: int) -> None:
    if steps < 1:
        raise ValueError("--steps must be positive.")
    root = _smoke_root(settings)
    _seed_everything(seed)
    torch.set_num_threads(options["cpu_threads"])
    encoder = "resnet18" if options["pretrained_encoder"] else "scratch"
    model = UNet(options["base_channels"], encoder)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"])
    weights = torch.ones(4)
    normal_train, normal_val, train_abnormal, val_abnormal = 70, 15, 316, 69
    if settings.train_on_unreviewed_masks:
        pairs = annotation_gate(settings, "train")
        counts = Counter((item.split, item.category == "Normal") for item, _ in pairs)
        normal_train, normal_val = counts["train", True], counts["val", True]
        train_abnormal, val_abnormal = counts["train", False], counts["val", False]
    train_steps = math.ceil(train_abnormal / (options["batch_size"] - math.floor(options["batch_size"] * fraction)))
    val_images = val_abnormal + normal_val

    def measure(side: int, batch: int, train: bool) -> float:
        model.train(train)
        x = torch.rand(batch, 1, side, side)
        y = torch.randint(0, 4, (batch, side, side))
        durations = []
        with torch.set_grad_enabled(train):
            for index in range(steps + 2):
                started = perf_counter()
                loss = mask_loss(model(x), y, weights)
                if train:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), options["gradient_clip"])
                    optimizer.step()
                if index >= 2:
                    durations.append(perf_counter() - started)
        return mean(durations)

    seconds_train = measure(256, options["batch_size"], True)
    # Interleave the resolutions so changes in machine load affect both estimates.
    model.eval()
    validation_inputs = {side: (torch.rand(1, 1, side, side), torch.randint(0, 4, (1, side, side)))
                         for side in (384, 512)}
    validation_times: dict[int, list[float]] = {384: [], 512: []}
    with torch.inference_mode():
        for index in range(steps + 2):
            for side in ((384, 512) if index % 2 == 0 else (512, 384)):
                x, y = validation_inputs[side]
                started = perf_counter()
                mask_loss(model(x), y, weights)
                if index >= 2:
                    validation_times[side].append(perf_counter() - started)
    estimates = {}
    for side, durations in validation_times.items():
        seconds_val = mean(durations)
        estimates[side] = {"validation_seconds_per_image": seconds_val,
                           "estimated_seconds_per_epoch": seconds_train * train_steps + seconds_val * val_images}
    report = {"dataset": "SYNTHETIC random tensors", "encoder": encoder, "crop": 256, "timed_steps": steps,
              "threads": torch.get_num_threads(), "train_batch_size": options["batch_size"],
              "train_abnormal": train_abnormal, "train_normal_available": normal_train, "train_steps": train_steps,
              "val_abnormal": val_abnormal, "val_normal": normal_val, "seconds_per_train_step": seconds_train,
              "training_epochs_configured": options["epochs"], "resolutions": estimates}
    name = f"{MARKER}resnet18_cpu_timing.json" if encoder == "resnet18" else f"{MARKER}cpu_timing.json"
    _json(_inside(root / name, root), report)
    LOG.info("SYNTHETIC CPU timing: %s", report)


def verify_training_isolation(settings: AnnotationSettings, pairs: list) -> None:
    """Cross-check loader eligibility with the independent split and reference manifests."""
    test_paths = {row["relative_path"] for row in read_rows(settings.metadata / "splits.csv")
                  if row["split"] == "test"}
    reference_paths = {row["image"] for row in read_rows(settings.metadata / "reference_set.csv")}
    rejected = sorted({item.image for item, _ in pairs if item.split not in ("train", "val")
                       or item.image in test_paths or item.image in reference_paths})
    if rejected:
        raise ValueError("Training manifest overlaps test or blinded references: " + ", ".join(rejected))


def committed_decision_rules(workspace: Path) -> str:
    """Require the embedded protocol to match committed README text exactly."""
    begin, end = "<!-- BEGIN PHASE4 RULES -->", "<!-- END PHASE4 RULES -->"
    readme_path = workspace / "README.md"
    committed = subprocess.run(["git", "show", "HEAD:README.md"], cwd=workspace,
                               capture_output=True, text=True, check=False)

    def protocol(document: str) -> str:
        if document.count(begin) != 1 or document.count(end) != 1:
            return ""
        return document.split(begin, 1)[1].split(end, 1)[0].strip()

    live = protocol(readme_path.read_text(encoding="utf-8")) if readme_path.is_file() else ""
    status = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "README.md"],
                            cwd=workspace, check=False)
    history = subprocess.run(["git", "log", "-1", "--format=%H", "-S", begin, "--", "README.md"],
                             cwd=workspace, capture_output=True, text=True, check=False)
    revision = history.stdout.strip()
    if (committed.returncode or not live or live != protocol(committed.stdout) or status.returncode
            or history.returncode or len(revision) not in (40, 64)):
        raise ValueError("Commit the exact Phase 4 decision rules in README.md before training.")
    return revision


def dispatch(args: argparse.Namespace) -> int:
    config = args.config.resolve()
    if getattr(args, "synthetic", False) and any(part.casefold() == "project_data" for part in config.parts):
        raise ValueError("--synthetic refuses configuration stored in project_data/.")
    doc = yaml.safe_load(config.read_text(encoding="utf-8"))
    settings = AnnotationSettings.load(config)
    if args.phase == "segmentation_cpu_timing":
        options, fraction = _options(doc, False)
        _timing(settings, options, fraction, args.steps, settings.seed)
        return 0
    synthetic = args.synthetic
    ai_masks = settings.train_on_unreviewed_masks and not synthetic
    partial = getattr(args, "partial", False)
    if synthetic and partial:
        raise ValueError("--synthetic and --partial are mutually exclusive.")
    options, fraction = _options(doc, synthetic)
    seed = settings.seed
    marker = MARKER if synthetic else "PARTIAL_" if partial else ""
    training = args.phase == "train_segmentation"
    threshold = doc.get("stone_scoring", {}).get("stone_min_area_px2_for_subset", 20)
    if type(threshold) is not int or threshold < 1:
        raise ValueError("The Stone subset threshold must be a positive integer.")
    root = _smoke_root(settings) if synthetic else settings.outputs / ("dev_runs" if partial else "segmentation")
    if partial and root.resolve() != root:
        raise ValueError("PARTIAL output directory cannot be redirected.")
    if synthetic:
        # Check the resolved config path too, before making any synthetic artifacts.
        if config.is_relative_to(settings.data) or config.is_relative_to(settings.workspace / "project_data"):
            raise ValueError("--synthetic refuses configuration stored in project_data/.")
    torch.set_num_threads(options["cpu_threads"])
    device_name = options["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_name)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    if args.phase in {"segmentation_overfit", "segmentation_ablation"}:
        if not synthetic:
            raise ValueError(f"{args.phase} requires --synthetic.")
        if args.phase == "segmentation_overfit":
            from .segmentation_overfit import overfit

            overfit(_inside(root / f"SYNTHETIC_overfit_{stamp}", root), seed, args.steps,
                    legacy_width_check=args.legacy_width_check)
        else:
            from .segmentation_ablation import run_ablation

            actual, _ = _options(doc, False)
            actual["pretrained_encoder"] = False
            directory = _inside(root / f"SYNTHETIC_ablation_{stamp}", root)
            run_ablation(directory, seed, args.steps, actual, tuple(dict.fromkeys(args.arms)),
                         random_crops=args.random_crops)
        return 0
    if synthetic:
        _inside(root / "SYNTHETIC_run.lock", root)
    with _run_lock(root, "SYNTHETIC_run.lock") if synthetic else _run_lock(settings.outputs):
        if training:
            requested_resume = getattr(args, "resume", None)
            resume = requested_resume.absolute() if requested_resume is not None else None
            if resume is not None:
                if (resume.resolve() != resume or resume.parent.parent != root
                        or resume.name != f"{marker}last.ckpt" or not resume.is_file()
                        or (marker and not resume.parent.name.startswith(marker))):
                    raise ValueError("--resume must point to last.ckpt in a run directory of the selected mode.")
                run = resume.parent
            else:
                run = root / f"{marker}{stamp}"
            if synthetic:
                data = _inside(run / f"{MARKER}data", root)
                pairs = _fixtures(data, seed, {"train", "val"})
                provenance = {"annotation_rounds": [], "split_sha256": None, "image_mask_manifest_sha256": None,
                              "synthetic_seed": seed}
                counts = Counter((item.split, item.category) for item, _ in pairs)
                for split in ("train", "val", "test"):
                    LOG.info("SYNTHETIC %s fixture counts: %s", split,
                             {category: counts[split, category] for category in CLASSES})
            else:
                data = settings.data
                minimums = {"train": doc["segmentation"].get("partial_min_train", 20),
                            "val": doc["segmentation"].get("partial_min_val", 8)}
                pairs = annotation_gate(settings, "train", partial_minimums=minimums if partial else None)
                verify_training_isolation(settings, pairs)
                rules_commit = committed_decision_rules(settings.workspace)
                LOG.info("Phase 4 decision rules commit: %s", rules_commit)
                provenance = {
                    "phase4_decision_rules_commit": rules_commit,
                    "preregistered_rules_commit": ORIGINAL_DECISION_RULES_COMMIT,
                    "annotation_rounds": sorted({item.cohort_round for item, _ in pairs}),
                    "split_sha256": digest(settings.metadata / "splits.csv"),
                    "image_mask_manifest_sha256": digest(settings.metadata / "image_mask_manifest.csv"),
                    "annotation_log_sha256": digest(settings.metadata / "annotation_log.csv"),
                    "annotation_method": "BiomedParse v1, SAM ViT-B, kidney-region thresholding and visual recovery"
                    if ai_masks else "human-reviewed polygons",
                }
                if settings.require_training_qc:
                    provenance["qc_flags_sha256"] = digest(settings.metadata / "qc_flags.csv")
            local_encoder = None
            provenance["train_on_unreviewed_masks"] = ai_masks
            provenance["mask_disclosure"] = MASK_DISCLOSURE if ai_masks else ""
            provenance["stone_min_area_px2_for_subset"] = threshold
            provenance["normal_max_fraction"] = fraction
            if options.get("epoch_samples"):
                provenance["normal_fraction"] = fraction
            provenance["config_sha256"] = digest(config)
            if partial:
                provenance["partial_minimums"] = minimums
            if options["pretrained_encoder"]:
                location = doc["segmentation"].get("encoder_weights")
                if not location:
                    raise ValueError("The pretrained encoder needs verified local ResNet-18 weights. Request approval before downloading.")
                local_encoder = (settings.workspace / location).resolve()
                if digest(local_encoder) != doc["segmentation"].get("encoder_weights_sha256"):
                    raise ValueError("Local encoder weight SHA-256 mismatch.")
                provenance["encoder_weights_sha256"] = digest(local_encoder)
                provenance["encoder_weights"] = "ResNet18_Weights.IMAGENET1K_V1"
            run.mkdir(parents=True, exist_ok=True)
            snapshot = config.read_bytes()
            if marker:
                snapshot = f"# {marker.rstrip('_')} phase 4 configuration snapshot\n".encode() + snapshot
            if resume is None:
                atomic_bytes(run / f"{marker}config.yaml", snapshot)
            groups = defaultdict(list)
            for item, path in pairs:
                groups[item.split].append((item, path))
            checkpoint = train_model(SegmentationDataset(data, groups["train"], options, train=True),
                                     SegmentationDataset(data, groups["val"], options), options, fraction,
                                     seed, device, run, provenance, local_encoder, marker, resume=resume)
            _plot_history(run, checkpoint, marker)
            LOG.info("%sbest checkpoint %s SHA-256 %s", marker, checkpoint, digest(checkpoint))
            return 0

        checkpoint = args.checkpoint.absolute()
        if not args.final:
            raise ValueError("Segmentation evaluation requires --final.")
        refuse_partial(checkpoint)
        if synthetic:
            _inside(checkpoint, root)
            if not checkpoint.name.startswith(MARKER):
                raise ValueError("--synthetic requires a SYNTHETIC checkpoint in outputs/smoke.")
            provenance = torch.load(checkpoint, map_location="cpu", weights_only=True)["provenance"]
            classifier, ledger = _synthetic_classifier(), {}
            data = _inside(checkpoint.parent / f"{MARKER}data", root)
        else:
            refuse_partial(checkpoint, torch.load(checkpoint, map_location="cpu", weights_only=True))
            pairs = annotation_gate(settings, "test")
            classifier = load_classifier(settings.workspace, doc["app"])
            items, _ = load_cohorts(settings)
            ledger = load_ledger(settings.metadata / "annotation_log.csv", items, REVIEW_COLUMNS)
            data = settings.data
        sha = digest(checkpoint)
        segmenter = load_unet(checkpoint, synthetic=synthetic)
        if sha != digest(checkpoint):
            raise ValueError("Segmentation checkpoint changed during model load.")
        checkpoint_provenance = torch.load(checkpoint, map_location="cpu", weights_only=True)["provenance"]
        if not synthetic and train_on_unreviewed_masks(checkpoint_provenance) is not ai_masks:
            raise ValueError("Restore the annotation policy recorded when training the checkpoint.")
        if checkpoint_provenance["stone_min_area_px2_for_subset"] != threshold:
            raise ValueError("Restore the Stone threshold recorded before training.")
        if not synthetic and checkpoint_provenance["split_sha256"] != digest(settings.metadata / "splits.csv"):
            raise ValueError("The checkpoint split hash differs from the current frozen split.")
        options.update(image_size=segmenter.preprocessing["image_size"],
                       padding_value=segmenter.preprocessing["padding_value"])
        if preprocessing(options) != segmenter.preprocessing:
            raise ValueError("Segmentation checkpoint preprocessing does not match the loader.")
        lock_root = root / (f"{marker}locks")
        if synthetic:
            _inside(lock_root / "final_locks" / f"{MARKER}{sha}.json", root)
        claim_final_lock(lock_root, sha, force=args.force, synthetic=synthetic)
        if synthetic:
            pairs = _fixtures(data, provenance["synthetic_seed"], {"test"})
        directory = root / f"{marker}test_{stamp}"
        directory.mkdir(parents=True)
        figure = directory / f"{marker}examples.png" if synthetic else settings.outputs / "figures" / "segmentation_examples.png"
        explanations = directory / f"{marker}explanations.csv" if synthetic else settings.outputs / "explanations.csv"
        classifier_sha = None if synthetic else doc["app"]["checkpoint_sha256"]
        _json(directory / f"{marker}evaluation_provenance.json", {
            "dataset": "SYNTHETIC" if synthetic else "real", "checkpoint_sha256": sha,
            "classifier_checkpoint_sha256": classifier_sha, "forced": args.force,
            "stone_min_area_px2_for_subset": threshold,
            "train_on_unreviewed_masks": ai_masks, "mask_disclosure": MASK_DISCLOSURE if ai_masks else "",
            "cohort_freeze_sha256": None if synthetic else digest(settings.metadata / "cohort_freeze.json"),
        })
        report = evaluate(SegmentationDataset(data, pairs, options), classifier, segmenter, ledger,
                          directory, figure, explanations, sha, threshold, marker, args.force, classifier_sha,
                          ai_masks=ai_masks)
        if not synthetic:
            _json(settings.outputs / "segmentation" / "test_metrics.json", report)
        return 0

