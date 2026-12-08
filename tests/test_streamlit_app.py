"""Exercise Streamlit output through the production upload handler."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = f"""
from pathlib import Path
from app.ui.context import Context
from app.ui import analyze
ctx = Context.load(Path({str(ROOT / 'configs/config.yaml')!r}))
"""


def test_bad_upload_is_rendered_by_production_handler() -> None:
    app = AppTest.from_string(CONTEXT + """
analyze.handle_input(ctx, "corrupt.png", b"invalid image")
""").run(timeout=20)
    assert not app.exception
    assert [error.value for error in app.error] == [
        "Unsupported image: this tool only analyses kidney CT slices similar to its training data."
    ]
    assert not app.get("imgs")


@pytest.mark.parametrize("category", ["Normal", "Cyst"])
def test_upload_handler_result_states(category: str) -> None:
    app = AppTest.from_string(CONTEXT + f"""
from io import BytesIO
from PIL import Image
from src.kidney_ct.inference import Classifier, Segmenter
from src.kidney_ct.segmentation import preprocessing
import torch
from torch import nn

class ClassifierStub(nn.Module):
    def forward(self, inputs):
        return torch.tensor({[[6, 0, 0, 0] if category == "Normal" else [0, 6, 0, 0]]!r}, dtype=torch.float)

def segment(inputs):
    if {category == "Normal"!r}:
        raise AssertionError("Normal should bypass the segmenter")
    logits = torch.zeros((1, 4, 32, 32))
    logits[:, 1, 10:20, 10:20] = 5
    return logits

segmenter = Segmenter(segment, preprocessing({{"image_size": 32, "padding_value": 0}}), "fixture")
analyze.models = lambda *_: (Classifier(ClassifierStub(), ctx.settings["preprocessing"], "stub"), segmenter)
analyze.input_validator = lambda *_: object()
analyze.validate_input = lambda *_: None
image = BytesIO()
Image.new("RGB", (256, 208)).save(image, format="PNG")
analyze.handle_input(ctx, "fixture.png", image.getvalue())
""").run(timeout=20)
    assert not app.exception
    assert len(app.get("imgs")) == (1 if category == "Normal" else 3)
    assert len(app.get("download_button")) == (0 if category == "Normal" else 2)
    notice = [m.value for m in app.info]
    if category == "Cyst":
        assert any(heading.value == "Generated mask" for heading in app.subheader)
    else:
        assert any(heading.value == "Normal" for heading in app.subheader)
        assert not notice


def test_streamlit_entry_renders() -> None:
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py")).run(timeout=25)
    assert not app.exception
    assert app.title[0].value == "Analyze a kidney CT slice"
    assert len(app.get("file_uploader")) == 1


def test_rejected_input_exposes_neither_class_nor_mask() -> None:
    app = AppTest.from_string(CONTEXT + """
from io import BytesIO
from PIL import Image
from src.kidney_ct.inference import UploadError, UploadProblem
from src.kidney_ct.input_validation import REJECTION_MESSAGE
analyze.models = lambda *_: (object(), object())
analyze.input_validator = lambda *_: object()
def reject(*_):
    raise UploadError(UploadProblem.DISTRIBUTION)
def forbidden(*_):
    raise AssertionError("prediction executed after rejection")
analyze.validate_input = reject
analyze.predict = forbidden
st = analyze.st
st.session_state["ct_result"] = "stale"
buffer = BytesIO()
Image.new("L", (200, 180)).save(buffer, format="PNG")
analyze.handle_input(ctx, "fixture.png", buffer.getvalue())
assert "ct_result" not in st.session_state
""").run(timeout=20)
    assert not app.exception
    assert len(app.error) == 1
    assert not app.subheader and not app.get("imgs") and not app.get("download_button")
