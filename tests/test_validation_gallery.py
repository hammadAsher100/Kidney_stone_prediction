import pytest
import json
from pathlib import Path
from app.ui.sample_picker import inventory
from app.ui.validation_gallery import CLASSES, select_cases


def test_gallery_excludes_nonvalidation_and_repeated_groups():
    rows, split = [], []
    for name in CLASSES:
        for i, group in enumerate(["sealed", "a", "a", "b", "c"]):
            path = f"{name}/{i}"
            rows.append(dict(image=path, category=name, group=group))
            split.append(
                dict(
                    relative_path=path,
                    group_id=group,
                    split="test" if i == 0 else "val",
                    is_duplicate_excluded="false",
                    **{"class": name},
                )
            )
    chosen = select_cases(rows[::-1], split)
    assert [r["image"] for r in chosen] == [f"{c}/{i}" for c in CLASSES for i in (1, 3)]
    with pytest.raises(ValueError):
        select_cases(rows, split[:-2])


def test_sample_manifest_has_exactly_two_distinct_slices_per_class():
    manifest = Path(__file__).resolve().parents[1] / "app/ui/sample_cases.json"
    records = json.loads(manifest.read_bytes())
    split = "relative_path,group_id,class,split,is_duplicate_excluded\n" + "".join(
        f"{r['image']},{r['group']},{r['category']},val,false\n" for r in records
    )
    chosen = inventory(manifest.read_bytes(), split.encode())
    assert [row["category"] for row in chosen] == [c for c in CLASSES for _ in range(2)]
    with pytest.raises(ValueError):
        inventory(manifest.read_bytes(), split.replace(",val,", ",test,", 1).encode())
    records[1]["image_sha256"] = records[0]["image_sha256"]
    with pytest.raises(ValueError):
        inventory(json.dumps(records).encode(), split.encode())
