"""One balanced set of real validation frames for interactive analysis and comparison."""

from hashlib import sha256
import json
from pathlib import Path

import streamlit as st

CLASSES = ("Normal", "Cyst", "Tumor", "Stone")


def samples(ctx):
    """Load the attributed, bundled public demonstration frames."""
    root = ctx.workspace / "app/assets/samples"
    records = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if len(records) != 8 or any(sum(r["category"] == c for r in records) != 2 for c in CLASSES):
        raise ValueError("Expected two samples per class.")
    frames = []
    for row in records:
        path = root / row["file"]
        content = path.read_bytes()
        if sha256(content).hexdigest() != row["sha256"]:
            raise ValueError("Sample image changed.")
        frames.append((row, content))
    return frames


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
            st.caption(f"Up to {limits['max_bytes'] / 1048576:g} MiB Ã‚Â· Minimum "
                       f"{limits['min_width']} Ãƒâ€” {limits['min_height']} px")
    st.subheader("Sample images")
    try:
        frames = samples(ctx)
    except (OSError, ValueError, KeyError):
        st.info("Samples are unavailable. You can still upload a CT slice.")
        return (uploaded.name, uploaded.getvalue()) if uploaded is not None else None
    with st.container(key="ct_sample_buttons"):
        for cols, indices in [(st.columns(4), range(4)), (st.columns(4), range(4, 8))]:
            for col, i in zip(cols, indices):
                col.button(sample_name(frames[i][0], i), key=f"sample_button_{i}",
                           width="stretch", on_click=choose, args=(i,))
    if uploaded is not None:
        return uploaded.name, uploaded.getvalue()
    index = st.session_state.get("ct_chosen_index")
    if index is not None:
        row, content = frames[index]
        st.caption(f"Selected sample Ã‚Â· {sample_name(row, index)}")
        return row["file"], content
    return None
