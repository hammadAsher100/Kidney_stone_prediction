"""Read the configured app contract and archived experiment artifacts."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path

import yaml
from src.kidney_ct.annotation_colors import DISPLAY_COLORS
from src.kidney_ct.segmentation_artifacts import load_final_report


@dataclass(frozen=True)
class Context:
    workspace: Path
    data: Path
    settings: dict
    segmentation: dict

    @classmethod
    def load(cls, path: Path) -> "Context":
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        workspace = (path.parent / config["paths"]["workspace"]).resolve()
        segmentation = {**config["segmentation"], "train_on_unreviewed_masks":
                        config["annotation"].get("train_on_unreviewed_masks", False)}
        app = {**config["app"], "colors": {name: list(rgb) for name, rgb in DISPLAY_COLORS.items()}}
        return cls(workspace, workspace / config["paths"]["project_data"], app, segmentation)

    @property
    def model_dir(self) -> Path:
        return (self.workspace / self.settings["checkpoint"]).parent

    def artifact(self, name: str) -> Path:
        return self.workspace / self.settings["artifacts"][name]

    def retained_test(self) -> list[dict[str, str]]:
        return [r for r in csv_rows(self.data / "metadata/splits.csv")
                if r["split"] == "test" and r["is_duplicate_excluded"] == "false"
                and r.get("exclusion_reason", "none") == "none"]

    def segmentation_report(self) -> dict:
        return load_final_report(self.workspace / self.segmentation["metrics"])


def csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def json_data(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
