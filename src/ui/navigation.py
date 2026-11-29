from __future__ import annotations

import streamlit as st

PAGES = [
    "Dashboard",
    "Upload MRI",
    "Image Preprocessing",
    "Segmentation Analysis",
    "Classification",
    "Model Evaluation",
    "About & Limitations",
]

PAGE_ICONS = {
    "Dashboard": "activity",
    "Upload MRI": "upload",
    "Image Preprocessing": "sliders",
    "Segmentation Analysis": "scan",
    "Classification": "tag",
    "Model Evaluation": "chart",
    "About & Limitations": "shield",
}


def page_slug(label: str) -> str:
    return label.lower().replace("&", "and").replace(" ", "-")


_SLUG_TO_PAGE = {page_slug(page): page for page in PAGES}


def page_from_slug(slug: str | None) -> str:
    if not slug:
        return PAGES[0]
    return _SLUG_TO_PAGE.get(slug.lower(), PAGES[0])


def current_page() -> str:
    return page_from_slug(st.query_params.get("page"))


def go_to(page: str) -> None:
    if page not in PAGES:
        raise ValueError(f"Unknown page: {page}")
    st.query_params["page"] = page_slug(page)
    st.rerun()
