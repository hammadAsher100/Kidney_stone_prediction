"""Build a verified image-only ZIP and a self-contained GPU notebook."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import yaml

from .annotation_data import AnnotationSettings, read_rows
from .auto_trial import prepare_auto_trial, trial_root
from .files import atomic_bytes, digest, staging_file

MODULES = ("__init__", "config", "files", "copy_data", "dedup", "split", "annotation_data",
           "annotation_geometry", "annotation_proposal", "auto_trial", "biomedparse_v1")
RUNNER = '''
import logging
from collections import Counter
from pathlib import Path
import re
from zipfile import ZipFile
from PIL import Image
import yaml
from src.kidney_ct.annotation_data import AnnotationItem, AnnotationSettings
from src.kidney_ct.annotation_proposal import SamBoxPredictor
from src.kidney_ct.auto_trial import run_trial_images
from src.kidney_ct.biomedparse_v1 import load_text_predictor, model_record
from src.kidney_ct.files import digest

logging.basicConfig(level=logging.INFO)
root = Path.cwd()
config = root / "trial_config.yaml"
settings = AnnotationSettings.load(config)
options = yaml.safe_load(config.read_text())["auto_trial"]
archive = root / "auto_trial_images.zip"
if digest(archive) != EXPECTED_ZIP_SHA:
    raise ValueError("Use the exact 30-image ZIP supplied with this notebook.")
items = []
with ZipFile(archive) as images:
    for name in images.namelist():
        match = re.fullmatch(r"(cyst|tumor|stone)_[0-9]{5}\\.(?:jpg|jpeg|png)", name, re.I)
        if match is None:
            raise ValueError("Unexpected non-image ZIP member.")
        category = match[1].title()
        relative = f"images/{category}/{name}"
        path = settings.data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(images.read(name))
        with Image.open(path) as image:
            width, height = image.size
        items.append(AnnotationItem(relative, category, "train", name, width, height, "frozen-handoff"))
if Counter(item.category for item in items) != {"Cyst": 10, "Stone": 10, "Tumor": 10}:
    raise ValueError("Expected ten images per class.")
predict = load_text_predictor(root / "BiomedParse", settings.checkpoint.parent / "biomedparse_v1.pt",
                              root / "clip_tokenizer")
run_trial_images(settings, items, predict, SamBoxPredictor(settings), "SAM ViT-B",
                 set(options["published_ct_prompts"]), options, model_record())
'''

INSTALL = '''
# Enable only after reviewing AUTO_TRIAL_GPU.md and selecting a Linux CUDA GPU.
INSTALL_REVIEWED_DEPENDENCIES = False
if not INSTALL_REVIEWED_DEPENDENCIES:
    raise RuntimeError("Review and explicitly enable the Linux package setup.")
import shutil
if shutil.which("uv") is None:
    run(sys.executable, "-m", "pip", "install", "uv")
run("uv", "venv", "--seed", "--python", "3.11", str(root / ".venv"))
python = str(root / ".venv/bin/python")
run(python, "-m", "pip", "install", "wheel", "setuptools<70", "ninja", "packaging")
run(python, "-m", "pip", "install", "torch==2.3.1", "torchvision==0.18.1",
    "--index-url", "https://download.pytorch.org/whl/cu121")
repo = root / "BiomedParse"
if not repo.exists():
    run("git", "clone", "https://github.com/microsoft/BiomedParse", str(repo))
    run("git", "-C", str(repo), "checkout", "--detach", "db5c10782dab2377db4f68bbc03f71c54572e51b")
requirements = (repo / "assets/requirements/requirements.txt").read_text().splitlines()
requirements = [line for line in requirements if line.strip() and not line.lstrip().startswith(("#", "git+"))]
run(python, "-m", "pip", "install", "scipy==1.11.4", "matplotlib==3.8.4", "pydantic<2", *requirements)
run(python, "-m", "pip", "install", "--no-build-isolation",
    "git+https://github.com/MaureenZOU/detectron2-xyz.git@42121d75e10d9f858f3a91b6a39f5722c02868f0")
run(python, "-m", "pip", "install",
    "git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf")
run(python, "-c", "import torch; assert torch.cuda.is_available(), 'Enable CUDA'; import detectron2, segment_anything")
'''

ASSETS = '''
import getpass
from urllib.request import urlopen
if not (root / "auto_trial_images.zip").is_file():
    raise FileNotFoundError("Place the supplied image ZIP in auto_trial_workspace.")
weights = root / "outputs/annotation_checkpoints"
if not (weights / "sam_vit_b_01ec64.pth").is_file():
    raise FileNotFoundError("Stage your existing SAM ViT-B file before continuing.")
# Public tokenizer text assets only. The only checkpoint fetched is the approved BiomedParse file.
clip = root / "clip_tokenizer"
clip.mkdir(exist_ok=True)
revision = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
for name in ("vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json"):
    destination = clip / name
    if not destination.is_file():
        with urlopen(f"https://huggingface.co/openai/clip-vit-base-patch32/resolve/{revision}/{name}",
                     timeout=45) as response:
            destination.write_bytes(response.read())
env = os.environ.copy()
try:
    env["HF_TOKEN"] = os.environ.get("HF_TOKEN") or getpass.getpass("Hugging Face read token: ")
    run(python, "-m", "src.kidney_ct.biomedparse_v1", "--output",
        str(weights / "biomedparse_v1.pt"), env=env)
finally:
    env.pop("HF_TOKEN", None)
'''


def build_handoff(config: Path) -> tuple[Path, Path]:
    settings = AnnotationSettings.load(config)
    items = prepare_auto_trial(settings)
    folder = trial_root(settings) / "gpu_handoff"
    archive = folder / "auto_trial_images.zip"
    notebook = folder / "auto_trial_gpu.ipynb"
    manifest = {row["new_relative_path"]: row["sha256"]
                for row in read_rows(settings.metadata / "copy_manifest.csv")}
    expected = {}
    with staging_file(archive) as stage:
        with ZipFile(stage, "w", ZIP_DEFLATED) as out:
            for item in items:
                image = settings.data / item.image
                expected[image.name] = manifest[item.image]
                if digest(image) != expected[image.name]:
                    raise ValueError(f"Image hash differs from the copy manifest: {item.image}")
                out.write(image, image.name)
        with ZipFile(stage) as written:
            if len(written.namelist()) != 30 or set(written.namelist()) != set(expected):
                raise ValueError("Handoff must contain exactly 30 distinct images.")
            if any(sha256(written.read(name)).hexdigest() != value for name, value in expected.items()):
                raise ValueError("An image failed verification after zipping.")
        stage.replace(archive)
    doc = yaml.safe_load(config.read_text(encoding="utf-8"))
    annotation = doc["annotation"]
    annotation["proposal"].update(device="cuda", checkpoint="outputs/annotation_checkpoints/sam_vit_b_01ec64.pth")
    portable = yaml.safe_dump({"seed": doc["seed"], "split": doc["split"], "annotation": annotation,
                               "auto_trial": doc["auto_trial"], "paths": {"workspace": ".",
                               "project_data": "trial_images", "outputs": "outputs"}})
    sources = {f"src/kidney_ct/{name}.py": Path(__file__).with_name(f"{name}.py").read_text(encoding="utf-8")
               for name in MODULES}
    sources["trial_config.yaml"] = portable
    sources["gpu_trial.py"] = f"EXPECTED_ZIP_SHA = {digest(archive)!r}\n" + RUNNER
    bootstrap = (
        "from pathlib import Path\nimport os, subprocess, sys\n"
        "root = Path.cwd() / 'auto_trial_workspace'\nroot.mkdir(exist_ok=True)\n"
        "def run(*args, **kwargs):\n    subprocess.run(list(args), cwd=root, check=True, **kwargs)\n"
        f"embedded_files = {sources!r}\n"
        "for relative, content in embedded_files.items():\n"
        "    destination = root / relative\n    destination.parent.mkdir(parents=True, exist_ok=True)\n"
        "    destination.write_text(content, encoding='utf-8')\n"
    )
    cells = [
        ("markdown", "# Kidney CT automatic annotation trial\n\nSelect a Linux CUDA GPU in Colab or Kaggle. "
         "Read AUTO_TRIAL_GPU.md before enabling installation. Place the supplied auto_trial_images.zip "
         "in auto_trial_workspace/. Stage the existing SAM checkpoint at "
         "auto_trial_workspace/outputs/annotation_checkpoints/sam_vit_b_01ec64.pth."),
        ("code", bootstrap),
        ("code", INSTALL),
        ("markdown", "## Authenticate privately\n\nSign in to Hugging Face, accept the BiomedParse gated terms "
         "and create a read token. Use the masked prompt. The credential goes only into the download subprocess environment."),
        ("code", ASSETS),
        ("code", 'offline = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}\n'
         'offline.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")\n'
         'run(python, str(root / "gpu_trial.py"), env=offline)\n'
         'print((root / "outputs/auto_trial/trial_summary.csv").read_text())\n'),
        ("markdown", "## Review\n\nOpen outputs/auto_trial/review_sheets/ in the runtime file browser. "
         "All proposals remain unapproved. Proposal yield and QC flags do not measure accuracy."),
    ]
    payload = {"nbformat": 4, "nbformat_minor": 5,
               "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
               "cells": [{"cell_type": kind, "id": f"trial-{i}", "metadata": {}, "source": source.splitlines(True),
                          **({"execution_count": None, "outputs": []} if kind == "code" else {})}
                         for i, (kind, source) in enumerate(cells)]}
    atomic_bytes(notebook, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    return archive, notebook


CPU_INSTALL = '''
import shutil
if shutil.which("uv") is None:
    run(sys.executable, "-m", "pip", "install", "uv")
run("uv", "venv", "--seed", "--python", "3.11", str(root / ".venv-cpu"))
python = str(root / ".venv-cpu/bin/python")
run(python, "-m", "pip", "install", "wheel", "setuptools<70", "ninja", "packaging")
run(python, "-m", "pip", "install", "torch==2.6.0", "torchvision==0.21.0",
    "--index-url", "https://download.pytorch.org/whl/cpu")
repo = root / "BiomedParse"
if not repo.exists():
    run("git", "clone", "https://github.com/microsoft/BiomedParse", str(repo))
    run("git", "-C", str(repo), "checkout", "--detach", "db5c10782dab2377db4f68bbc03f71c54572e51b")
requirements = (repo / "assets/requirements/requirements.txt").read_text().splitlines()
requirements = [line for line in requirements if line.strip() and not line.lstrip().startswith(
    ("#", "git+", "deepspeed==", "mpi4py=="))]
# The pinned v1 inference path does not import DeepSpeed. Use MPI's bundled Linux CPU runtime.
run(python, "-m", "pip", "install", "scipy==1.11.4", "matplotlib==3.8.4", "mpi4py-mpich==3.1.5",
    *requirements)
build_env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
build_env.update(MAX_JOBS="2", FORCE_CUDA="0", CUDA_VISIBLE_DEVICES="")
run(python, "-m", "pip", "install", "--no-build-isolation",
    "git+https://github.com/MaureenZOU/detectron2-xyz.git@42121d75e10d9f858f3a91b6a39f5722c02868f0",
    env=build_env)
run(python, "-m", "pip", "install",
    "git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf")
run(python, "-c", "import torch; assert torch.version.cuda is None; from detectron2 import _C; "
    "from mpi4py import MPI; import segment_anything; print('CPU package preflight passed')", env=build_env)
'''

CPU_ASSETS = '''
from shutil import copy2
from urllib.request import urlopen
from google.colab import userdata

weights = root / "outputs/annotation_checkpoints"
weights.mkdir(parents=True, exist_ok=True)
sam = weights / "sam_vit_b_01ec64.pth"
if not sam.exists():
    copy2("/content/sam_vit_b_01ec64.pth", sam)
checkpoint = weights / "biomedparse_v1.pt"
revision = "e473e5b2b1a3f44649734afd3dc7cf1770aaa9e2"
cache = Path(os.environ.get("HF_HUB_CACHE",
    str(Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))) / "hub")))
cached = cache / "models--microsoft--BiomedParse" / "snapshots" / revision / checkpoint.name
uploaded = Path("/content/biomedparse_v1.pt")
if not checkpoint.exists():
    local = uploaded if uploaded.is_file() else cached
    if local.is_file():
        checkpoint.symlink_to(local.resolve())
env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
try:
    if not checkpoint.is_file():
        env["HF_TOKEN"] = userdata.get("HF_TOKEN")
    run(python, "-m", "src.kidney_ct.biomedparse_v1", "--output", str(checkpoint), env=env)
finally:
    env.pop("HF_TOKEN", None)
clip = root / "clip_tokenizer"
clip.mkdir(exist_ok=True)
revision = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
for name in ("vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json"):
    target = clip / name
    if not target.is_file():
        with urlopen(f"https://huggingface.co/openai/clip-vit-base-patch32/resolve/{revision}/{name}",
                     timeout=45) as response:
            target.write_bytes(response.read())
'''

CPU_BATCH = '''
BATCH_DIR = Path("/content/ai_batches")
if not (BATCH_DIR / "batches_index.csv").is_file():
    BATCH_DIR = Path("/content/ai_baches")
if not (BATCH_DIR / "batches_index.csv").is_file():
    raise FileNotFoundError("Set BATCH_DIR to the uploaded folder containing batches_index.csv and the batch ZIPs.")
BATCH = "batch_09_train_cyst"
LIMIT = 1  # Start with one image. Change to 0 only when ready to run this entire TRAIN batch.

offline = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
offline.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
run(python, "-m", "src.kidney_ct.colab_ai_batch", "--batch-dir", str(BATCH_DIR),
    "--batch", BATCH, "--device", "cpu", "--limit", str(LIMIT), env=offline)
run_name = BATCH + (f"_pilot_{LIMIT}" if LIMIT else "")
batch_output = root / "batch_work" / run_name
'''


def build_cpu_batch_handoff(config: Path) -> Path:
    """Package CPU setup and one-batch inference as a Colab notebook without bundling data."""
    settings = AnnotationSettings.load(config)
    notebook = trial_root(settings) / "cpu_handoff" / "colab_ai_batches_cpu.ipynb"
    doc = yaml.safe_load(config.read_text(encoding="utf-8"))
    annotation = doc["annotation"]
    annotation["proposal"].update(device="cpu", checkpoint="outputs/annotation_checkpoints/sam_vit_b_01ec64.pth")
    portable = yaml.safe_dump({"seed": doc["seed"], "split": doc["split"], "annotation": annotation,
                               "auto_trial": doc["auto_trial"], "paths": {"workspace": ".",
                               "project_data": "trial_images", "outputs": "outputs"}})
    sources = {f"src/kidney_ct/{name}.py": Path(__file__).with_name(f"{name}.py").read_text(encoding="utf-8")
               for name in (*MODULES, "colab_ai_batch")}
    sources["trial_config.yaml"] = portable
    bootstrap = (
        "from pathlib import Path\nimport os, subprocess, sys\n"
        "root = Path('/content/auto_trial_cpu_workspace')\nroot.mkdir(parents=True, exist_ok=True)\n"
        "def run(*args, **kwargs):\n    subprocess.run(list(args), cwd=root, check=True, **kwargs)\n"
        f"embedded_files = {sources!r}\n"
        "for relative, content in embedded_files.items():\n"
        "    destination = root / relative\n    destination.parent.mkdir(parents=True, exist_ok=True)\n"
        "    destination.write_text(content, encoding='utf-8')\n"
    )
    cells = [
        ("markdown", "# BiomedParse v1 and SAM on Colab CPU\n\n"
         "This is a CPU adaptation of the pinned 2D v1 inference path. Select a standard CPU runtime. "
         "Upload the indexed ai_batches folder and sam_vit_b_01ec64.pth. The setup cell installs a Python 3.11 "
         "CPU environment and builds Detectron2; the first run may be slow. Run the one-image pilot before the "
         "whole selected TRAIN batch. Full GPU-free model inference has not been verified by the workspace checks."),
        ("code", bootstrap),
        ("code", CPU_INSTALL),
        ("code", CPU_ASSETS),
        ("code", CPU_BATCH),
        ("code", 'from shutil import make_archive\nfrom google.colab import files\n'
         'archive = make_archive(f"/content/{run_name}_results", "zip", root_dir=batch_output)\n'
         'files.download(archive)\n'),
    ]
    payload = {"nbformat": 4, "nbformat_minor": 5,
               "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
               "cells": [{"cell_type": kind, "id": f"cpu-{i}", "metadata": {}, "source": source.splitlines(True),
                          **({"execution_count": None, "outputs": []} if kind == "code" else {})}
                         for i, (kind, source) in enumerate(cells)]}
    atomic_bytes(notebook, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    return notebook
