import pytest
from app.ui.validation_gallery import CLASSES, select_cases


def test_gallery_excludes_nonvalidation_and_repeated_groups():
    rows, split = [], []
    for name in CLASSES:
        for i,group in enumerate(["sealed","a","a","b","c"]):
            path = f"{name}/{i}"
            rows.append(dict(image=path,category=name,group=group))
            split.append(dict(relative_path=path,group_id=group,split="test" if i==0 else "val",
                              is_duplicate_excluded="false",**{"class":name}))
    chosen = select_cases(rows[::-1],split)
    assert [r["image"] for r in chosen]==[f"{c}/{i}" for c in CLASSES for i in (1,3)]
    with pytest.raises(ValueError):
        select_cases(rows,split[:-2])
