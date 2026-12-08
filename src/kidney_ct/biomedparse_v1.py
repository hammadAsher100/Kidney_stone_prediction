"""Fetch the approved checkpoint and adapt the pinned v1 inference."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from importlib.machinery import PathFinder, SourceFileLoader
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import is_zipfile

from .files import digest, staging_file

REPOSITORY = "https://github.com/microsoft/BiomedParse"
COMMIT = "db5c10782dab2377db4f68bbc03f71c54572e51b"
REVISION = "e473e5b2b1a3f44649734afd3dc7cf1770aaa9e2"
NAME = "biomedparse_v1.pt"
SIZE = 1803167371
SHA256 = "66716517a59e5b8060dc87732a4d65fea1f699ecec3f6a8440749f3ea2b917dc"
LICENCE = "CC-BY-NC-SA-4.0"
URL = f"https://huggingface.co/microsoft/BiomedParse/resolve/{REVISION}/{NAME}"


def verify_checkpoint(path: Path) -> None:
    if path.name != NAME or not path.is_file() or path.stat().st_size != SIZE or digest(path) != SHA256:
        raise ValueError("The pinned BiomedParse v1 checkpoint failed its filename, size, or SHA-256 check.")


class _PrivateRedirect(HTTPRedirectHandler):
    """Keep the Hugging Face credential off third-party CDN requests."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("Checkpoint redirect must use HTTPS.")
        request = super().redirect_request(req, fp, code, msg, headers, newurl)
        if request is not None:
            request.remove_header("Authorization")
        return request


def fetch_checkpoint(path: Path) -> None:
    """Stream one pinned checkpoint using a process-only token and publish verified bytes."""
    if path.name != NAME:
        raise ValueError(f"Destination must be named {NAME}.")
    if path.exists():
        verify_checkpoint(path)
        return
    token = os.environ.get("HF_TOKEN", "")
    if not re.fullmatch(r"hf_[A-Za-z0-9]+", token):
        raise ValueError("Set HF_TOKEN in this process after accepting the model's gated terms.")
    request = Request(URL)
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    hashed = sha256()
    size = 0
    try:
        with staging_file(path) as stage:
            with build_opener(_PrivateRedirect()).open(request, timeout=60) as response, stage.open("wb") as stream:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    size += len(chunk)
                    if size > SIZE:
                        raise ValueError("Checkpoint exceeds the pinned byte count.")
                    hashed.update(chunk)
                    stream.write(chunk)
            if size != SIZE or hashed.hexdigest() != SHA256:
                raise ValueError("Downloaded checkpoint failed the pinned byte count or SHA-256 check.")
            stage.replace(path)
    except HTTPError as error:
        raise ValueError(f"BiomedParse v1 download returned HTTP {error.code}. Check gated access.") from None
    except (URLError, TimeoutError):
        raise ValueError("The connection to the pinned BiomedParse v1 checkpoint failed.") from None


def model_record() -> dict[str, str | int]:
    return {"model": "Microsoft BiomedParse v1 (2D)", "repository": REPOSITORY,
            "repository_commit": COMMIT, "checkpoint_file": NAME, "checkpoint_url": URL,
            "checkpoint_sha256": SHA256, "checkpoint_size_bytes": SIZE,
            "checkpoint_licence": LICENCE, "loader": "torch.load(weights_only=True)"}


CPU_ADAPTATION = "biomedparse-v1-pytorch-cpu-v1"
_CPU_REPLACEMENTS = {
    "inference_utils.inference": ((".cuda()", '.to("cpu")'),),
    "modeling.language.misc": (
        ("nltk.download('punkt', quiet=True)", ""),
        ("nltk.download('averaged_perceptron_tagger', quiet=True)", ""),
    ),
    "modeling.language.vlpencoder": ((".cuda()", '.to("cpu")'),),
    "modeling.architectures.seem_model_demo": (("torch.cuda.current_device()", '"cpu"'),),
    "modeling.vision.encoder.ops.functions.ms_deform_attn_func": (
        ("raise ModuleNotFoundError(info_string)", "MSDA = None"),
        (
            "        ctx.im2col_step = im2col_step",
            '        if not value.is_cuda:\n'
            '            return ms_deform_attn_core_pytorch(value, value_spatial_shapes, sampling_locations, attention_weights)\n'
            '        ctx.im2col_step = im2col_step',
        ),
    ),
}


class _CPUCodeLoader(SourceFileLoader):
    def get_code(self, fullname: str):
        filename = self.get_filename(fullname)
        source = self.get_data(filename).decode("utf-8")
        for old, new in _CPU_REPLACEMENTS[fullname]:
            if old not in source:
                raise ImportError(f"Pinned CPU patch anchor is missing in {fullname}.")
            source = source.replace(old, new)
        return compile(source, filename, "exec", dont_inherit=True)


class _CPUImports:
    def __init__(self, source: Path) -> None:
        self.source = source

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _CPU_REPLACEMENTS:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or not spec.origin or not Path(spec.origin).resolve().is_relative_to(self.source):
            raise ImportError(f"Expected {fullname} under the pinned BiomedParse source.")
        spec.loader = _CPUCodeLoader(fullname, spec.origin)
        return spec


@contextmanager
def _cpu_import_scope(source: Path, enabled: bool):
    """Route explicit CPU imports without editing the verified checkout or Torch."""
    if not enabled:
        yield
        return
    if any(name in sys.modules for name in _CPU_REPLACEMENTS):
        raise RuntimeError("Start BiomedParse CPU inference in a fresh Python process.")
    finder = _CPUImports(source)
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)


def load_text_predictor(source: Path, checkpoint: Path, tokenizer: Path, *, device: str = "cuda"):
    """Use upstream inference while preventing downloads of the unused BERT model."""
    import numpy as np
    from PIL import Image
    import torch

    if device not in ("cpu", "cuda"):
        raise ValueError("Choose cpu or cuda for pinned BiomedParse v1.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("A CUDA runtime is unavailable. Use the explicit CPU handoff.")
    if device == "cpu":
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    source, tokenizer = source.resolve(), tokenizer.resolve()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if head != COMMIT or subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=source).returncode:
        raise ValueError("Use the clean pinned BiomedParse v1 source checkout.")
    if not all((tokenizer / name).is_file() for name in ("vocab.json", "merges.txt")):
        raise ValueError("Stage the pinned CLIP tokenizer files locally before loading.")
    verify_checkpoint(checkpoint)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(source))
    with _cpu_import_scope(source, device == "cpu"):
        from modeling import build_model
        from modeling.BaseModel import BaseModel
        from modeling.language import vlpencoder
        from inference_utils.inference import interactive_infer_image
        from utilities.arguments import load_opt_from_config_files
        from utilities.constants import BIOMED_CLASSES
        from utilities.distributed import init_distributed

        opt = load_opt_from_config_files([str(source / "configs/biomedparse_inference.yaml")])
        opt["CUDA"] = device == "cuda"
        opt = init_distributed(opt)
        text = opt["MODEL"]["TEXT"]
        if text["TOKENIZER"] != "clip":
            raise ValueError("The pinned adapter supports only the released CLIP path.")
        text["PRETRAINED_TOKENIZER"] = str(tokenizer)
        original = vlpencoder.AutoModel
        try:
            vlpencoder.AutoModel = SimpleNamespace(from_pretrained=lambda _name: torch.nn.Identity())
            model = BaseModel(opt, build_model(opt))
        finally:
            vlpencoder.AutoModel = original
    try:
        checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=True,
                                      mmap=is_zipfile(checkpoint))
    except Exception as error:
        raise ValueError(f"weights_only=True failed ({type(error).__name__}); no unsafe fallback was attempted.") from None
    if not isinstance(checkpoint_state, dict):
        raise ValueError("Unexpected BiomedParse v1 checkpoint payload.")
    state = model.model.state_dict()
    usable = {key: value for key, value in checkpoint_state.items()
              if key in state and getattr(value, "shape", None) == state[key].shape}
    missing = set(dict(model.model.named_parameters())) - usable.keys()
    if missing:
        raise ValueError(f"BiomedParse checkpoint did not populate {len(missing)} model parameters.")
    model.model.load_state_dict(usable, strict=False)
    del checkpoint_state, usable, state
    model = model.eval().to(device)
    with torch.no_grad():
        model.model.sem_seg_head.predictor.lang_encoder.get_text_embeddings(
            BIOMED_CLASSES + ["background"], is_eval=True)

    class TextPredictor:
        def predict_many(self, rgb: np.ndarray, prompts: list[str]) -> np.ndarray:
            return np.asarray(interactive_infer_image(model, Image.fromarray(rgb), prompts))

        def __call__(self, rgb: np.ndarray, prompt: str) -> np.ndarray:
            return self.predict_many(rgb, [prompt])[0]

    return TextPredictor()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch only the approved, pinned BiomedParse v1 checkpoint.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    try:
        fetch_checkpoint(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    logging.info("Verified %s (%d bytes, SHA-256 %s)", NAME, SIZE, SHA256)
