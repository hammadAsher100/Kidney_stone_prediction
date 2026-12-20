"""Start the offline-friendly Kidney CT dashboard."""

from pathlib import Path
import sys
import subprocess
import tomllib

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

ROOT = Path(__file__).resolve().parents[1]
PORT = tomllib.loads((ROOT / ".streamlit/config.toml").read_text(encoding="utf8"))["server"]["port"]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ui import analyze, method, performance
from app.ui.context import Context
from app.ui.theme import theme


def top_navigation(name, pages):
    with st.container(key="ct_native_nav", horizontal=True, vertical_alignment="center"):
        st.markdown(f"**{name}**")
        for page in pages:
            if page.title == "Annotation Quality":
                continue
            st.page_link(page, label=page.title, icon=page.icon)


def main() -> None:
    ctx = Context.load(ROOT / "app/config.yaml")
    name = ctx.settings["name"]
    st.set_page_config(page_title=name, layout="wide", initial_sidebar_state="collapsed")
    theme()

    def page(render):
        def run() -> None:
            render(ctx)
        return run

    pages = [
        st.Page(page(analyze.render), title="Analyze", icon=":material/radiology:", url_path="analyze", default=True),
        st.Page(page(performance.render), title="Performance", icon=":material/analytics:", url_path="performance"),
        st.Page(page(method.render), title="Dataset and Method", icon=":material/dataset:", url_path="method"),
    ]
    navigation = st.navigation(pages, position="hidden")
    top_navigation(name,pages)
    navigation.run()


if __name__ == "__main__":
    if get_script_run_ctx(suppress_warning=True) is None:
        # Support running this file directly with Python as well.
        raise SystemExit(subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()),
             "--server.port", str(PORT)], cwd=ROOT
        ))
    main()
