import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from kidney_ct import copy_data
from kidney_ct.config import CLASSES
from kidney_ct.files import digest, long_path


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    source = tmp_path / "raw"
    for label in CLASSES:
        folder = source / label.lower()
        folder.mkdir(parents=True)
        Image.new("RGB", (10, 11), (8, 25, 45)).save(folder / "z.jpg")
    Image.new("RGB", (11, 12), (40, 11, 200)).save(source / "normal" / "a.PNG")
    return source


def _hashes(root: Path) -> dict[str, str]:
    return {file.relative_to(root).as_posix(): digest(file)
            for file in root.rglob("*") if file.is_file()}


def test_copy_resumes_after_interrupt_without_replacing_verified_files(
    raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "project_data"
    baseline = _hashes(raw)
    real_copy = copy_data.shutil.copy2
    calls = 0

    def interrupt_second(source: Path, staging: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            staging.write_bytes(b"partial copy")
            raise KeyboardInterrupt
        real_copy(source, staging)

    monkeypatch.setattr(copy_data.shutil, "copy2", interrupt_second)
    with pytest.raises(KeyboardInterrupt):
        copy_data.copy_dataset(raw, data)
    first = data / "images" / "Normal" / "normal_00001.PNG"
    assert first.read_bytes() == (raw / "normal" / "a.PNG").read_bytes()
    first_stat = first.stat()
    assert not list(data.rglob("*.part"))
    assert not (raw / "normal" / "a.PNG").stat().st_mode & stat.S_IWUSR
    assert (raw / "normal" / "z.jpg").stat().st_mode & stat.S_IWUSR

    monkeypatch.setattr(copy_data.shutil, "copy2", real_copy)
    images, report = copy_data.copy_dataset(raw, data)
    assert (len(images), report.copied, report.skipped_verified, len(report.failures)) == (5, 4, 1, 0)
    assert first.stat().st_ino == first_stat.st_ino
    assert first.stat().st_mtime_ns == first_stat.st_mtime_ns
    assert _hashes(raw) == baseline
    assert sorted(_hashes(data / "images").values()) == sorted(baseline.values())
    assert report.read_only_verified == 5
    _, rerun = copy_data.copy_dataset(raw, data)
    assert (rerun.copied, rerun.skipped_verified, rerun.mismatches) == (0, 5, 0)


def test_existing_mismatch_is_preserved_and_other_copies_continue(raw: Path, tmp_path: Path) -> None:
    data = tmp_path / "project_data"
    target = data / "images" / "Normal" / "normal_00001.PNG"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing conflicting file")
    _, report = copy_data.copy_dataset(raw, data)
    assert report.mismatches == len(report.failures) == 1
    assert report.copied == 4
    assert target.read_bytes() == b"existing conflicting file"
    assert (raw / "normal" / "a.PNG").stat().st_mode & stat.S_IWUSR
    assert not (data / "metadata" / "copy_manifest.csv").exists()


def test_disk_preflight_runs_before_copying(raw: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(copy_data.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    data = tmp_path / "project_data"
    _, report = copy_data.copy_dataset(raw, data)
    assert report.copied == 0
    assert "Insufficient disk space" in report.failures[0]
    assert not data.exists()


def test_copy_supports_working_paths_beyond_windows_legacy_limit(raw: Path, tmp_path: Path) -> None:
    data = tmp_path.joinpath(*(["long_directory_" + "x" * 45] * 5), "project_data")
    assert len(str(data)) > 260
    images, report = copy_data.copy_dataset(raw, data)
    assert len(images) == report.copied == 5
    assert not report.failures
    assert long_path(data / "metadata" / "copy_manifest.csv").is_file()
