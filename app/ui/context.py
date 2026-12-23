"""Load the small set of settings needed by the Streamlit app."""

from dataclasses import dataclass
import json
from pathlib import Path

import yaml
from src.kidney_ct.annotation_colors import DISPLAY_COLORS


@dataclass(frozen=True)
class Context:
    workspace: Path
    settings: dict
    segmentation: dict

    @classmethod
    def load(cls, path: Path) -> "Context":
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        workspace = (path.parent / config["paths"]["workspace"]).resolve()
        segmentation = config["segmentation"]
        app = {**config["app"], "colors": {name: list(rgb) for name, rgb in DISPLAY_COLORS.items()}}
        return cls(workspace, app, segmentation)


def json_data(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
