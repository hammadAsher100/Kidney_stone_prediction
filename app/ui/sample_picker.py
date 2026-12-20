"""One balanced set of real validation frames for interactive analysis and comparison."""

from hashlib import sha256
import json
from pathlib import Path

import streamlit as st

CLASSES = ("Normal", "Cyst", "Tumor", "Stone")


def select_cases(rows, split):
    valid = {
        r["relative_path"]: r
        for r in split
        if r["split"] == "val" and r["is_duplicate_excluded"] == "false"
    }
    selected = []
    for label in CLASSES:
        groups = set()
        for row in sorted(rows, key=lambda r: r["image"]):
            item = valid.get(row["image"])
            if (
                not item
                or item["class"] != label
                or row["category"] != label
                or row["group"] != item["group_id"]
                or row["group"] in groups
            ):
                continue
            groups.add(row["group"])
            selected.append(row)
            if len(groups) == 2:
                break
        if len(groups) != 2:
            raise ValueError("Two verified validation groups are needed per class.")
    return selected


@st.cache_data(show_spinner=False)
def inventory(manifest: bytes, split: bytes):
    import csv
    from io import StringIO

    records = json.loads(manifest)
    rows = csv.DictReader(StringIO(split.decode("utf-8-sig")))
    selected = select_cases(records, rows)
    if len(records) != 8 or len({r["image_sha256"] for r in selected}) != 8:
        raise ValueError("Expected eight distinct samples")
    return selected


def samples(ctx):
    records = inventory(
        Path(__file__).with_name("sample_cases.json").read_bytes(),
        (ctx.data / "metadata/splits.csv").read_bytes(),
    )
    frames = []
    for row in records:
        path = ctx.data / row["image"]
        content = path.read_bytes()
        if sha256(content).hexdigest() != row["image_sha256"]:
            raise ValueError("Sample image changed")
        frames.append((row, content))
    return frames



DEMO_INDICES = (0, 2, 4, 5, 6, 7)


def choose(index):
    st.session_state["ct_chosen_index"] = index
    st.session_state["ct_upload_revision"] = st.session_state.get("ct_upload_revision", 0) + 1


def upload_changed():
    st.session_state["ct_chosen_index"] = None


def sample_name(row, i):
    return f"{row['category']} {i % 2 + 1}"


def picker(ctx, extensions):
    """Keep upload and sample controls available throughout analysis."""
    limits = ctx.settings["upload"]
    with st.container(key="ct_intake"):
        left, right = st.columns([1.1, 1], vertical_alignment="center", gap="large")
        with left:
            st.html('<div class="ct-kicker">CT ANALYSIS</div>')
            st.title("Analyze a kidney CT slice")
            st.write("Upload a slice or select a sample to run prediction.")
        with right:
            revision = st.session_state.get("ct_upload_revision", 0)
            uploaded = st.file_uploader(
                "Upload a CT slice", type=extensions, key=f"ct_upload_{revision}",
                label_visibility="collapsed", on_change=upload_changed,
            )
            st.caption(f"Up to {limits['max_bytes'] / 1048576:g} MiB · Minimum "
                       f"{limits['min_width']} × {limits['min_height']} px")
    st.subheader("Sample images")
    try:
        frames = samples(ctx)
    except (OSError, ValueError, KeyError):
        st.info("Samples are unavailable. You can still upload a CT slice.")
        return (uploaded.name, uploaded.getvalue()) if uploaded is not None else None
    with st.container(key="ct_sample_buttons"):
        for cols, indices in [(st.columns(3), DEMO_INDICES[:3]), (st.columns(3), DEMO_INDICES[3:])]:
            for col, i in zip(cols, indices):
                col.button(sample_name(frames[i][0], i), key=f"sample_button_{i}",
                           width="stretch", on_click=choose, args=(i,))
    if uploaded is not None:
        return uploaded.name, uploaded.getvalue()
    index = st.session_state.get("ct_chosen_index")
    if index is not None:
        row, content = frames[index]
        st.caption(f"Selected sample · {sample_name(row, index)}")
        return Path(row["image"]).name, content
    return None
