"""One balanced set of real validation frames for interactive analysis and comparison."""

from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageOps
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


@st.cache_data(show_spinner=False)
def thumb(content):
    buf = BytesIO()
    with Image.open(BytesIO(content)) as image:
        preview = ImageOps.contain(image.convert("L"), (480, 350))
        preview.save(buf, "JPEG", quality=90)
    return b64encode(buf.getvalue()).decode("ascii")


def choose(index):
    st.session_state["ct_chosen_index"] = index


def sample_name(row, i):
    return f"{row['category']} · {i % 2 + 1}"


def picker(ctx, extensions):
    """Return only the original bytes to the existing upload and inference handler."""
    index = st.session_state.get("ct_chosen_index")
    if index is not None:
        try:
            frames = samples(ctx)
            row, content = frames[index]
        except (OSError, ValueError, IndexError, KeyError):
            st.error(
                "The sample is unavailable. Choose another image or upload a slice."
            )
            st.button("Back to samples", on_click=choose, args=(None,))
            return None
        with st.container(key="ct_selection"):
            back, label, advance = st.columns([1, 2, 1], vertical_alignment="center")
            back.button(
                "All samples",
                icon=":material/arrow_back:",
                on_click=choose,
                args=(None,),
            )
            label.markdown(f"**{sample_name(row, index)}**  ·  Validation image")
            advance.button(
                "Next sample",
                icon=":material/arrow_forward:",
                on_click=choose,
                args=((index + 1) % len(frames),),
            )
        return Path(row["image"]).name, content

    limits = ctx.settings["upload"]
    with st.container(key="ct_intake"):
        left, right = st.columns([1.1, 1], vertical_alignment="center", gap="large")
        with left:
            st.html('<div class="ct-kicker">RESEARCH WORKSPACE</div>')
            st.title("Analyze a kidney CT slice")
            st.write(
                "Upload a slice or choose a sample to see the predicted class and highlighted regions."
            )
        with right:
            uploaded = st.file_uploader(
                "Upload a CT slice",
                type=extensions,
                key="ct_upload",
                label_visibility="collapsed",
            )
            st.caption(
                f"JPEG or PNG  ·  Up to {limits['max_bytes'] / 1048576:g} MiB  ·  "
                f"At least {limits['min_width']} × {limits['min_height']} px"
            )
    if uploaded is not None:
        st.caption("The upload check measures similarity to the training data. A non-kidney CT may still pass.")
        return uploaded.name, uploaded.getvalue()

    try:
        frames = samples(ctx)
    except (OSError, ValueError, KeyError):
        st.info(
            "The eight validation samples are unavailable. You can still upload a CT image."
        )
        return None
    st.html(
        '<div class="ct-library"><h2>Sample images</h2><span>8 slices · 2 per class</span></div>'
    )
    styles = []
    for i, (_, content) in enumerate(frames):
        styles.append(
            f".st-key-pick_{i} button::before{{background-image:url(data:image/jpeg;base64,{thumb(content)})}}"
        )
    st.html("<style>" + "".join(styles) + "</style>")
    with st.container(key="ct_samples"):
        for start in (0, 4):
            for i, col in enumerate(st.columns(4), start):
                col.button(
                    sample_name(frames[i][0], i),
                    key=f"pick_{i}",
                    width="stretch",
                    on_click=choose,
                    args=(i,),
                )
    st.caption(
        "Sample labels come from the validation set. Select a slice to run the model."
    )
    return None
