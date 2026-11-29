from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import streamlit as st

from src.config import PROJECT_ROOT
from src.preprocessing import as_uint8
from src.ui.icons import icon
from src.ui.navigation import go_to, page_slug
from src.validation import ALLOWED_EXTENSIONS

_BADGE_STATES = {"success", "warning", "error", "neutral"}


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} GB"


def channel_count(mode: str) -> str:
    mapping = {
        "L": "1 (grayscale)",
        "LA": "2 (grayscale + alpha)",
        "RGB": "3 (RGB)",
        "RGBA": "4 (RGBA)",
        "I": "1 (16/32-bit grayscale)",
        "I;16": "1 (16-bit grayscale)",
        "F": "1 (floating-point grayscale)",
    }
    return mapping.get(mode, f"Converted from {mode}")


def dataset_summary() -> tuple[str, str]:
    root = PROJECT_ROOT / "data"
    if not root.is_dir():
        return "Not configured", "No local data directory was found."
    count = sum(
        1 for path in root.rglob("*") if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS
    )
    if count == 0:
        return "No images detected", "Add licensed research images under data/."
    return f"{count} local image files", str(root.relative_to(PROJECT_ROOT))


def system_device_text() -> str:
    import torch

    cuda = "available" if torch.cuda.is_available() else "not available"
    return f"CUDA {cuda}; application inference configured for CPU"


def model_status(bundle: object | None, error: str | None) -> tuple[str, str]:
    if bundle is not None:
        return "success", "Checkpoint loaded"
    if error:
        return "error", "Checkpoint load failed"
    return "neutral", "No checkpoint loaded"


def status_badge_html(label: str, state: str = "neutral") -> str:
    selected = state if state in _BADGE_STATES else "neutral"
    return (
        f'<span class="med-badge {selected}"><span class="med-dot"></span>'
        f"{escape(label)}</span>"
    )


def render_header(title: str, subtitle: str, badges: list[str] | None = None) -> None:
    badge_html = "".join(badges or [])
    st.markdown(
        f'<div class="med-header"><div class="med-header-main">'
        f'<div class="med-eyebrow">MEDVISION AI</div>'
        f'<h1 class="med-title">{escape(title)}</h1>'
        f'<p class="med-subtitle">{escape(subtitle)}</p>'
        f'</div><div class="med-header-tags">{badge_html}</div></div>',
        unsafe_allow_html=True,
    )


def render_sidebar(
    current_page: str,
    segmentation_badge: str,
    classification_badge: str,
    device_text: str,
) -> None:
    from src.ui.navigation import PAGES, PAGE_ICONS

    links: list[str] = []
    for page in PAGES:
        active = " active" if page == current_page else ""
        links.append(
            f'<a class="med-nav-link{active}" href="?page={page_slug(page)}" target="_self">'
            f'<span class="med-nav-icon">{icon(PAGE_ICONS[page], 18)}</span>'
            f"<span>{escape(page)}</span></a>"
        )

    st.sidebar.markdown(
        f'<div class="med-brand"><div class="med-brand-mark">{icon("activity", 24)}</div>'
        f'<div><div class="med-brand-name">MEDVISION AI</div>'
        f'<div class="med-brand-subtitle">Medical Image Analysis<br>Research Platform</div>'
        f"</div></div>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("".join(links), unsafe_allow_html=True)
    st.sidebar.markdown("---")
    st.sidebar.markdown('<div class="med-side-section">System information</div>', unsafe_allow_html=True)
    st.sidebar.markdown(
        f'<div style="font-size:0.78rem;line-height:1.9">{segmentation_badge}<br>'
        f"{classification_badge}</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        f'<div style="color:#94a3b8;font-size:0.7rem;line-height:1.55;margin-top:0.8rem">'
        f"{escape(device_text)}</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        '<div class="med-info" style="font-size:0.72rem">Research prototype only. '
        "Not for clinical use.</div>",
        unsafe_allow_html=True,
    )


def metric_card_html(label: str, value: str, caption: str | None = None) -> str:
    caption_html = (
        f'<div class="med-metric-caption">{escape(caption)}</div>' if caption else ""
    )
    return (
        f'<div class="med-metric"><div class="med-metric-label">{escape(label)}</div>'
        f'<div class="med-metric-value">{escape(value)}</div>{caption_html}</div>'
    )


def metric_card(label: str, value: str, caption: str | None = None) -> None:
    st.markdown(metric_card_html(label, value, caption), unsafe_allow_html=True)


def feature_card(
    title: str,
    description: str,
    icon_name: str,
    action_label: str,
    page: str,
    key: str,
    primary: bool = False,
) -> None:
    with st.container():
        st.markdown(
            f'<div class="med-card"><div class="med-card-icon">{icon(icon_name, 20)}</div>'
            f'<div class="med-card-title">{escape(title)}</div>'
            f'<div class="med-card-text">{escape(description)}</div></div>',
            unsafe_allow_html=True,
        )
        if st.button(
            action_label,
            key=key,
            use_container_width=True,
            type="primary" if primary else "secondary",
        ):
            go_to(page)


def empty_state(
    title: str,
    message: str,
    icon_name: str = "info",
    action_label: str | None = None,
    page: str | None = None,
    key: str | None = None,
    primary: bool = False,
) -> None:
    st.markdown(
        f'<div class="med-empty"><div class="med-empty-icon">{icon(icon_name, 26)}</div>'
        f'<div class="med-empty-title">{escape(title)}</div>'
        f'<div class="med-empty-text">{escape(message)}</div></div>',
        unsafe_allow_html=True,
    )
    if action_label and page and key:
        if st.button(
            action_label,
            key=key,
            use_container_width=True,
            type="primary" if primary else "secondary",
        ):
            go_to(page)


def info_panel(title: str, message: str) -> None:
    st.markdown(
        f'<div class="med-info"><strong>{escape(title)}</strong><br>{escape(message)}</div>',
        unsafe_allow_html=True,
    )


def error_panel(message: str) -> None:
    st.markdown(
        f'<div class="med-error">{escape(message)}</div>',
        unsafe_allow_html=True,
    )


def render_upload_panel(
    label: str,
    key: str,
    supported: str = "PNG, JPEG, TIFF and BMP 2D MRI slices",
) -> object | None:
    st.markdown(
        f'<div class="med-upload-intro"><div class="med-card-icon">{icon("upload", 22)}</div>'
        f'<div class="med-card-title">Drop an MRI slice here</div>'
        f'<div class="med-card-text">{escape(supported)}</div></div>',
        unsafe_allow_html=True,
    )
    return st.file_uploader(label, type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"], key=key)


def image_panel(title: str, image: np.ndarray, caption: str | None = None) -> None:
    data = np.asarray(image)
    display = data if data.dtype == np.uint8 and data.ndim in (2, 3) else as_uint8(data)
    with st.container():
        st.markdown(
            f'<div class="med-image-card"><div class="med-image-title">{escape(title)}</div>',
            unsafe_allow_html=True,
        )
        options = {"use_container_width": True, "clamp": True}
        if display.ndim == 2:
            options["channels"] = "GRAY"
        st.image(display, **options)
        if caption:
            st.markdown(
                f'<div class="med-image-caption">{escape(caption)}</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)


def status_rows(rows: list[tuple[str, str]]) -> str:
    return "".join(
        f'<div class="med-status-row"><span class="med-status-key">{escape(key)}</span>'
        f'<span class="med-status-value">{escape(value)}</span></div>'
        for key, value in rows
    )


def render_footer() -> None:
    st.markdown(
        '<div class="med-footer"><span class="med-disclaimer">Educational and research '
        "prototype. Not a medical device.</span> Uploaded images stay in session memory and "
        "are not written to disk. No result on this page is a diagnosis.</div>",
        unsafe_allow_html=True,
    )


def local_report_files() -> list[Path]:
    report_dir = PROJECT_ROOT / "reports"
    if not report_dir.is_dir():
        return []
    return sorted(
        (path for path in report_dir.glob("*.json") if path.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
