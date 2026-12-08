"""Start the offline-friendly Kidney CT dashboard."""

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ui import analyze, examples, method, performance
from app.ui.components import DISCLAIMER
from app.ui.context import Context
from app.ui.theme import brand, theme


def main() -> None:
    ctx = Context.load(ROOT / "configs/config.yaml")
    name = ctx.settings["name"]
    st.set_page_config(page_title=name, layout="wide", initial_sidebar_state="collapsed")
    theme()
    wordmark, _ = brand(name, ctx.settings["colors"]["Normal"])
    st.logo(wordmark, size="large")

    def page(render):
        def run() -> None:
            render(ctx)
        return run

    navigation = st.navigation([
        st.Page(page(analyze.render), title="Analyze", icon=":material/radiology:", default=True),
        st.Page(page(examples.render), title="Test Examples", icon=":material/image_search:", url_path="examples"),
        st.Page(page(performance.render), title="Performance", icon=":material/analytics:", url_path="performance"),
        st.Page(page(method.render), title="Dataset and Method", icon=":material/dataset:", url_path="method"),
    ], position="top")
    with st.container(key="about", horizontal=True, horizontal_alignment="right"):
        with st.popover("About", icon=":material/info:", type="tertiary"):
            st.write(name)
            st.caption(DISCLAIMER)
    navigation.run()


if __name__ == "__main__":
    main()
