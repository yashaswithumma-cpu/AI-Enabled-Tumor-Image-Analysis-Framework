from __future__ import annotations

from src.ui.components import (
    channel_count,
    dataset_summary,
    format_bytes,
    icon,
    local_report_files,
    metric_card_html,
    status_badge_html,
)
from src.ui.navigation import PAGES, page_from_slug, page_slug
from src.visualization import make_metric_bar_figure


def test_format_bytes() -> None:
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.0 KB"


def test_channel_count_mapping() -> None:
    assert channel_count("L") == "1 (grayscale)"
    assert channel_count("RGB") == "3 (RGB)"
    assert channel_count("I;16").startswith("1 (16-bit")


def test_status_badge_escapes_text_and_state() -> None:
    badge = status_badge_html("<unsafe>", "unknown")
    assert "&lt;unsafe&gt;" in badge
    assert "med-badge neutral" in badge


def test_metric_card_html_is_escaped() -> None:
    card = metric_card_html("Dice", "91.2%", "<ground truth>")
    assert "Dice" in card
    assert "91.2%" in card
    assert "&lt;ground truth&gt;" in card


def test_dataset_summary_is_safe_when_missing() -> None:
    title, detail = dataset_summary()
    assert isinstance(title, str)
    assert isinstance(detail, str)
    assert title


def test_local_report_files_returns_list() -> None:
    assert isinstance(local_report_files(), list)


def test_icon_returns_inline_svg() -> None:
    rendered = icon("scan", 20)
    assert rendered.startswith("<svg")
    assert 'data-icon="scan"' in rendered
    assert 'width="20"' in rendered


def test_page_slug_roundtrip() -> None:
    for page in PAGES:
        assert page_from_slug(page_slug(page)) == page
    assert page_from_slug("unknown") == PAGES[0]


def test_metric_bar_figure_accepts_real_values() -> None:
    figure = make_metric_bar_figure({"accuracy": 0.8, "dice": 0.65})
    assert figure is not None
