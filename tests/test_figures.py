from pathlib import Path

from PIL import Image

from kidney_ct.config import CLASSES
from kidney_ct.dedup import Fingerprint, scan_hamming
from kidney_ct.figures import class_counts_figure, duplicate_contact_sheet


def test_figures_publish_valid_pngs(tmp_path: Path) -> None:
    stages = {
        name: {"raw": 2, "after_removal": 2, "final_retained": 1}
        for name in CLASSES
    }
    records = []
    for index in (1, 2):
        path = tmp_path / f"normal_{index:05d}.png"
        Image.new("L", (16, 16), color=index * 32).save(path)
        records.append(Fingerprint(path.name, "Normal", str(index), str(index), 0))
    counts = tmp_path / "figures" / "class_counts.png"
    samples = tmp_path / "figures" / "dup_samples.png"
    class_counts_figure(stages, counts)
    selected = duplicate_contact_sheet(tmp_path, records, scan_hamming(records, 0),
                                       (0,), 1, 42, samples)
    assert len(selected) == 1
    for figure_path in (counts, samples):
        with Image.open(figure_path) as image:
            assert image.format == "PNG"
            image.verify()
