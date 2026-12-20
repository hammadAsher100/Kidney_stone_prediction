"""Render small dashboard elements consistently across pages."""

from html import escape
from io import BytesIO
from pathlib import Path
from functools import lru_cache

from PIL import Image
import streamlit as st


DISCLAIMER = "Research model output. Not for clinical diagnosis."


def heading(eyebrow: str, title: str, description: str) -> None:
    st.html(f'<div class="ct-eyebrow">{escape(eyebrow)}</div>')
    st.title(title)
    st.caption(description)


@lru_cache(maxsize=16)
def lucide(name: str) -> str:
    """Render a bundled Lucide 0.468.0 asset at navigation size."""
    if not name.replace("-", "").isalnum():
        raise ValueError("Invalid icon")
    svg = (Path(__file__).resolve().parents[1]/"assets/lucide"/f"{name}.svg").read_text(encoding="utf8")
    svg = svg[svg.index("<svg"):].replace('width="24"', 'width="18"').replace('height="24"', 'height="18"')
    return " ".join(svg.replace("<svg", '<svg aria-hidden="true" focusable="false"',1).split())


def stats(values: list[tuple[str, str, str, str]]) -> None:
    fragments = []
    for icon, label, value, caption in values:
        icon = lucide(icon)
        label, value, caption = map(escape, (label, value, caption))
        fragments.append(f'<div class="ct-card"><div class="ct-icon" aria-hidden="true">{icon}</div>'
                         f'<div class="ct-label">{label}</div><div class="ct-value">{value}</div>'
                         f'<div class="ct-caption">{caption}</div></div>')
    st.html('<div class="ct-stat-grid">' + "".join(fragments) + "</div>")


def legend(colors: dict, *, normal: bool = False) -> None:
    categories = ("Normal", "Cyst", "Tumor", "Stone") if normal else ("Cyst", "Tumor", "Stone")
    chips = []
    for label in categories:
        color = ",".join(str(int(component)) for component in colors[label])
        chips.append(f'<span style="white-space:nowrap;margin-right:1.1rem">'
                     f'<span class="ct-chip" style="background:rgb({color})"></span>{label}</span>')
    st.html("".join(chips))


def png(image: Image.Image) -> bytes:
    target = BytesIO()
    image.save(target, format="PNG")
    return target.getvalue()


def saved_figure(path: Path, title: str, subtitle: str) -> None:
    with st.container(border=True, key=f"card_{title.lower().replace(' ', '_')}"):
        st.subheader(title)
        st.caption(subtitle)
        if path.is_file():
            st.image(str(path), width="stretch")
        else:
            st.info("Not available yet.")
