from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).with_name("styles.css")


@lru_cache(maxsize=1)
def _css() -> str:
    return CSS_PATH.read_text(encoding="utf-8")


def inject_css() -> None:
    st.markdown(f"<style>{_css()}</style>", unsafe_allow_html=True)
