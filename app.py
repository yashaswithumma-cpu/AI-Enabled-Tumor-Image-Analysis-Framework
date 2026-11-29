from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src.config import PROJECT_ROOT, AppConfig, load_config
from src.errors import InvalidImageError, ModelLoadError, PredictionError
from src.evaluation import evaluate_segmentation
from src.model_loader import ModelBundle, load_model_bundle
from src.prediction import predict_classification, predict_segmentation
from src.preprocessing import demo_heuristic_highlight, preprocess_image, prepare_mask
from src.ui.components import (
    channel_count,
    dataset_summary,
    empty_state,
    error_panel,
    feature_card,
    format_bytes,
    image_panel,
    info_panel,
    local_report_files,
    metric_card,
    model_status,
    render_footer,
    render_header,
    render_sidebar,
    render_upload_panel,
    status_badge_html,
    status_rows,
    system_device_text,
)
from src.ui.icons import icon
from src.ui.navigation import PAGES, current_page, go_to
from src.ui.theme import inject_css
from src.validation import validate_upload
from src.visualization import (
    create_overlay,
    make_analysis_figure,
    make_metric_bar_figure,
    make_probability_figure,
)

PAGE_SUBTITLES = {
    "Dashboard": "Research overview, live system status and guided workflow.",
    "Upload MRI": "Validate a 2D MRI slice in a private in-memory workspace.",
    "Image Preprocessing": "Configure and compare each image-processing stage.",
    "Segmentation Analysis": "Run and inspect a trained research segmentation checkpoint.",
    "Classification": "Run and inspect a trained research classification checkpoint.",
    "Model Evaluation": "Review genuine metrics from held-out data and ground truth.",
    "About & Limitations": "Project scope, technology, ethics and medical disclaimers.",
}

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "dice": "Dice coefficient",
    "iou": "Intersection over Union",
    "specificity": "Specificity",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "macro_f1": "Macro F1-score",
}

DISCLAIMER = (
    "This application is an educational and research prototype. It is not intended for "
    "medical diagnosis, treatment recommendations or clinical decision-making. Results "
    "must not replace evaluation by qualified medical professionals."
)

TRAINING_GUIDE = """
No trained checkpoint is loaded, so this application cannot produce a tumor mask or a
classification. Training is performed only from local research data that you obtain and
review under its own license.

Suitable public research datasets:
- LGG Brain MRI Segmentation (Kaggle, search `lgg-mri-segmentation`): 2D MRI slices with
  manually annotated masks. Review the dataset license and citation terms before use.
- BraTS (CBICA imaging portal): glioma MRI volumes with expert annotations. Access requires
  registration and acceptance of BraTS research-use terms. Convert volumes to 2D slices
  with a tool such as `scripts/prepare_brats_slices.py` after accepting those terms.

Segmentation data layout:
    data/segmentation/train/images/CASE_001.png
    data/segmentation/train/masks/CASE_001_mask.png
    data/segmentation/val/images/CASE_002.png
    data/segmentation/val/masks/CASE_002_mask.png

Classification data layout:
    data/classification/train/<class_name>/*.png
    data/classification/val/<class_name>/*.png
    data/classification/labels.json

Commands:
    python -m src.train --task segmentation \\
      --train-images data/segmentation/train/images \\
      --train-masks data/segmentation/train/masks \\
      --val-images data/segmentation/val/images \\
      --val-masks data/segmentation/val/masks \\
      --output models/segmentation_unet.pt --epochs 10

    python -m src.train --task classification \\
      --train-dir data/classification/train \\
      --val-dir data/classification/val \\
      --labels-file data/classification/labels.json \\
      --output models/classification_cnn.pt --epochs 10

Evaluate on held-out data:
    python -m src.evaluate --model models/segmentation_unet.pt \\
      --images data/segmentation/val/images \\
      --masks data/segmentation/val/masks --output reports/segmentation_metrics.json

Update `config/default_config.json` with the checkpoint paths and restart the app.
No accuracy value is claimed until a checkpoint is trained and evaluated on held-out data.
"""


@st.cache_data(show_spinner=False)
def cached_config() -> AppConfig:
    return load_config()


@st.cache_data(show_spinner=False)
def cached_device_text() -> str:
    return system_device_text()


@st.cache_resource(show_spinner=False)
def cached_model(path: str, modified_time: float) -> ModelBundle:
    return load_model_bundle(path, "cpu")


def resolve_project_path(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def try_load_model(path: str) -> tuple[ModelBundle | None, str | None]:
    resolved = resolve_project_path(path)
    if not resolved.is_file():
        return None, None
    try:
        return cached_model(str(resolved), resolved.stat().st_mtime), None
    except (ModelLoadError, OSError) as exc:
        return None, str(exc)


def reset_downstream() -> None:
    st.session_state.preprocessed = None
    st.session_state.segmentation_prediction = None
    st.session_state.classification_prediction = None
    st.session_state.demo_highlight = None
    st.session_state.preprocess_signature = None


def initialize_state() -> None:
    defaults = {
        "validated": None,
        "upload_key": None,
        "preprocessed": None,
        "segmentation_prediction": None,
        "classification_prediction": None,
        "demo_highlight": None,
        "preprocess_signature": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _shape_to_text(array: np.ndarray) -> str:
    return " x ".join(str(dimension) for dimension in array.shape)


def _mask_for_display(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if mask.shape == shape:
        return mask
    is_binary = np.issubdtype(mask.dtype, np.bool_) or np.issubdtype(mask.dtype, np.integer)
    source = mask.astype(np.uint8) if is_binary else mask.astype(np.float32)
    interpolation = cv2.INTER_NEAREST if is_binary else cv2.INTER_LINEAR
    resized = cv2.resize(source, (shape[1], shape[0]), interpolation=interpolation)
    return resized.astype(bool) if is_binary else resized.astype(np.float32)


def _flow_step(title: str, text: str, requires_model: bool = False) -> str:
    class_name = "med-flow-step requires-model" if requires_model else "med-flow-step"
    note = "<br><span style='color:#0284c7'>Requires trained weights</span>" if requires_model else ""
    return (
        f'<div class="{class_name}"><strong>{title}</strong><span>{text}{note}</span></div>'
    )


def _metric_value(value: object) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if 0.0 <= number <= 1.0:
            return f"{number * 100:.1f}%"
        return f"{number:.3f}"
    return str(value)


def _load_latest_report() -> tuple[Path | None, dict[str, object] | None]:
    for path in local_report_files():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and isinstance(payload.get("metrics"), dict):
            return path, payload
    return None, None


def _render_metric_grid(metrics: dict[str, object]) -> None:
    columns = st.columns(3)
    available = [key for key in METRIC_LABELS if key in metrics]
    if not available:
        info_panel("No scalar metrics", "This report does not contain scalar metric values.")
        return
    for index, key in enumerate(available):
        with columns[index % 3]:
            metric_card(METRIC_LABELS[key], _metric_value(metrics[key]))


def render_dashboard(
    config: AppConfig,
    segmentation_bundle: ModelBundle | None,
    classification_bundle: ModelBundle | None,
    segmentation_error: str | None,
    classification_error: str | None,
) -> None:
    st.markdown(
        f'<div class="med-card"><div class="med-eyebrow">Welcome</div>'
        f'<h2 class="med-title">AI-Powered Medical Image Analysis</h2>'
        f'<p class="med-subtitle">An educational research environment for MRI image '
        f"preprocessing, segmentation experiments and model evaluation.</p></div>",
        unsafe_allow_html=True,
    )
    if st.button("Upload MRI image", key="dashboard_upload", type="primary"):
        go_to("Upload MRI")

    st.subheader("Research modules")
    columns = st.columns(4)
    with columns[0]:
        feature_card(
            "MRI Image Processing",
            "Validate and prepare 2D MRI slices with reproducible preprocessing.",
            "image",
            "Open upload",
            "Upload MRI",
            "card_upload",
        )
    with columns[1]:
        feature_card(
            "AI Segmentation",
            "Run a locally trained checkpoint and inspect the predicted region overlay.",
            "scan",
            "Open analysis",
            "Segmentation Analysis",
            "card_segmentation",
            primary=segmentation_bundle is not None,
        )
    with columns[2]:
        feature_card(
            "Image Classification",
            "Inspect dataset-derived class probabilities from a trained classifier.",
            "tag",
            "Open classifier",
            "Classification",
            "card_classification",
            primary=classification_bundle is not None,
        )
    with columns[3]:
        feature_card(
            "Model Evaluation",
            "Review genuine metrics from held-out data and supplied ground truth.",
            "chart",
            "Open evaluation",
            "Model Evaluation",
            "card_evaluation",
        )

    st.subheader("System status")
    dataset_title, dataset_detail = dataset_summary()
    seg_state, seg_detail = model_status(segmentation_bundle, segmentation_error)
    cls_state, cls_detail = model_status(classification_bundle, classification_error)
    status_cols = st.columns(2)
    with status_cols[0]:
        st.markdown(
            '<div class="med-card">'
            + status_rows(
                [
                    ("Application", "Operational research prototype"),
                    ("Segmentation model", seg_detail),
                    ("Classification model", cls_detail),
                    ("Dataset", f"{dataset_title} — {dataset_detail}"),
                    ("Compute", cached_device_text()),
                ]
            )
            + "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div style="margin-top:0.6rem">{status_badge_html("Segmentation: " + seg_detail, seg_state)} '
            f'{status_badge_html("Classifier: " + cls_detail, cls_state)}</div>',
            unsafe_allow_html=True,
        )
    with status_cols[1]:
        st.markdown(
            '<div class="med-card">'
            + status_rows(
                [
                    ("Preprocessing size", f"{config.preprocessing.image_size} px"),
                    ("Normalization", config.preprocessing.normalization),
                    ("Noise reduction", "Enabled" if config.preprocessing.denoise else "Disabled"),
                    ("Contrast enhancement", "Enabled" if config.preprocessing.contrast else "Disabled"),
                    ("Segmentation threshold", f"{config.segmentation_threshold:.2f}"),
                    ("Segmentation checkpoint", config.segmentation_model),
                    ("Classification checkpoint", config.classification_model),
                ]
            )
            + "</div>",
            unsafe_allow_html=True,
        )

    st.subheader("Research workflow")
    flow_html = (
        '<div class="med-flow">'
        + _flow_step("MRI Upload", "Validate a supported 2D slice.")
        + '<div class="med-flow-arrow">&#8594;</div>'
        + _flow_step("Preprocessing", "Convert, resize, denoise and enhance contrast.")
        + '<div class="med-flow-arrow">&#8594;</div>'
        + _flow_step("Model Inference", "Run a locally trained checkpoint.", True)
        + '<div class="med-flow-arrow">&#8594;</div>'
        + _flow_step("Visualization", "Inspect images, masks and overlays.", True)
        + '<div class="med-flow-arrow">&#8594;</div>'
        + _flow_step("Evaluation", "Calculate metrics only with ground truth.")
        + "</div>"
    )
    st.markdown(flow_html, unsafe_allow_html=True)
    info_panel(
        "Privacy and scope",
        "Uploaded images are decoded in memory for this session and are not written to the project directory. Do not upload identifiable patient data.",
    )


def render_upload(config: AppConfig) -> None:
    uploaded = render_upload_panel("Choose an MRI slice", "mri_uploader")
    if uploaded is None:
        empty_state(
            "No image loaded",
            "Select a PNG, JPEG, TIFF or BMP 2D MRI slice to begin the research workflow.",
            icon_name="upload",
        )
        return

    key = str(getattr(uploaded, "file_id", uploaded.name))
    if st.session_state.upload_key != key:
        try:
            validated = validate_upload(uploaded.getvalue(), uploaded.name, config)
        except InvalidImageError as exc:
            st.session_state.validated = None
            st.session_state.upload_key = None
            reset_downstream()
            error_panel(str(exc))
            return
        st.session_state.validated = validated
        st.session_state.upload_key = key
        reset_downstream()
        info_panel("Validation passed", f"'{validated.name}' is ready for preprocessing.")

    validated = st.session_state.validated
    if validated is None:
        return

    preview_col, details_col = st.columns([1.35, 1])
    with preview_col:
        image_panel(
            "Original MRI preview",
            validated.gray8,
            f"Displayed from {validated.image_format} pixel data in grayscale.",
        )
    with details_col:
        st.markdown(
            '<div class="med-card"><div class="med-card-title">File information</div>'
            + status_rows(
                [
                    ("Filename", validated.name),
                    ("Dimensions", f"{validated.width} x {validated.height}"),
                    ("Format", validated.image_format),
                    ("Channels", channel_count(validated.mode)),
                    ("File size", format_bytes(validated.file_size)),
                    ("Stored on disk", "No — session memory only"),
                ]
            )
            + "</div>",
            unsafe_allow_html=True,
        )
        for warning in validated.warnings:
            st.markdown(
                f'<div class="med-info" style="margin-top:0.6rem">{warning}</div>',
                unsafe_allow_html=True,
            )
        if st.button("Continue to preprocessing", key="upload_continue", type="primary"):
            go_to("Image Preprocessing")


def render_preprocessing(config: AppConfig, active_bundle: ModelBundle | None) -> None:
    validated = st.session_state.validated
    if validated is None:
        empty_state(
            "No validated image",
            "Upload an MRI slice before configuring preprocessing.",
            icon_name="image",
            action_label="Upload MRI",
            page="Upload MRI",
            key="preprocess_upload_action",
            primary=True,
        )
        return

    base = config.preprocessing
    if active_bundle is not None:
        base = replace(
            base,
            image_size=active_bundle.input_size,
            normalization=active_bundle.normalization,
        )

    size_options = sorted({64, 128, 192, 256, 320, 512, base.image_size})
    controls_col, summary_col = st.columns([1.1, 1.9])
    with controls_col:
        st.markdown('<div class="med-card"><div class="med-card-title">Processing controls</div>', unsafe_allow_html=True)
        size = st.selectbox(
            "Resize dimension",
            options=size_options,
            index=size_options.index(base.image_size),
            disabled=active_bundle is not None,
            help="Locked to checkpoint input size when a model is loaded.",
        )
        normalization_options = ["minmax", "zscore"]
        normalization = st.selectbox(
            "Normalization",
            options=normalization_options,
            index=normalization_options.index(base.normalization),
            disabled=active_bundle is not None,
            help="Locked to checkpoint metadata when a model is loaded.",
        )
        denoise = st.checkbox("Noise reduction", value=base.denoise)
        denoise_h = st.slider(
            "Denoise strength",
            min_value=1,
            max_value=15,
            value=int(base.denoise_h),
            disabled=not denoise,
        )
        contrast = st.checkbox("Contrast enhancement (CLAHE)", value=base.contrast)
        clip_limit = st.slider(
            "CLAHE clip limit",
            min_value=0.5,
            max_value=5.0,
            value=float(base.clip_limit),
            step=0.25,
            disabled=not contrast,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    settings = replace(
        base,
        image_size=int(size),
        denoise=denoise,
        denoise_h=int(denoise_h),
        contrast=contrast,
        clip_limit=float(clip_limit),
        normalization=normalization,
    )
    result = preprocess_image(validated.gray8, settings)
    signature = (
        settings.image_size,
        denoise,
        denoise_h,
        contrast,
        round(clip_limit, 3),
        normalization,
    )
    if st.session_state.preprocess_signature != signature:
        st.session_state.segmentation_prediction = None
        st.session_state.classification_prediction = None
        st.session_state.demo_highlight = None
        st.session_state.preprocess_signature = signature
    st.session_state.preprocessed = result

    with summary_col:
        st.markdown(
            '<div class="med-card">'
            + status_rows(
                [
                    ("Original", _shape_to_text(result.original_gray8)),
                    ("Resized", _shape_to_text(result.resized8)),
                    ("Model input", _shape_to_text(result.model_input)),
                    ("Input range", f"{float(result.model_input.min()):.3f} to {float(result.model_input.max()):.3f}"),
                    ("Mode", settings.normalization),
                ]
            )
            + "</div>",
            unsafe_allow_html=True,
        )

    st.subheader("Before and after")
    first_row = st.columns(3)
    with first_row[0]:
        image_panel("Original", result.original_gray8, "Source grayscale pixels are preserved.")
    with first_row[1]:
        image_panel("Resized", result.resized8, f"Centered to {settings.image_size} x {settings.image_size}.")
    with first_row[2]:
        image_panel(
            "Normalized",
            result.model_input,
            f"Display scaled from {settings.normalization} values.",
        )
    second_row = st.columns(2)
    with second_row[0]:
        image_panel(
            "Noise-reduced",
            result.denoised8,
            "Non-local means denoising." if denoise else "Bypassed by current settings.",
        )
    with second_row[1]:
        image_panel(
            "Contrast-enhanced",
            result.enhanced8,
            "CLAHE local contrast." if contrast else "Bypassed by current settings.",
        )

    with st.expander("How these operations work"):
        st.markdown(
            "- **Conversion** maps RGB/RGBA or higher bit-depth images to 8-bit grayscale.\n"
            "- **Resizing** standardizes dimensions for model input.\n"
            "- **Noise reduction** suppresses acquisition noise without changing image size.\n"
            "- **CLAHE** improves local contrast in a controlled way.\n"
            "- **Normalization** converts pixels into the numeric range expected by the model."
        )
    if active_bundle is not None:
        info_panel(
            "Checkpoint-locked settings",
            f"Image size and normalization are locked to {active_bundle.input_size} px and "
            f"{active_bundle.normalization}.",
        )


def render_segmentation(
    config: AppConfig,
    segmentation_bundle: ModelBundle | None,
    segmentation_error: str | None,
) -> None:
    state, detail = model_status(segmentation_bundle, segmentation_error)
    st.markdown(status_badge_html(f"Segmentation model: {detail}", state), unsafe_allow_html=True)
    if segmentation_error:
        error_panel(segmentation_error)

    result = st.session_state.preprocessed
    if result is None:
        empty_state(
            "Preprocessed image required",
            "Upload and preprocess an MRI slice before running segmentation analysis.",
            icon_name="image",
            action_label="Go to preprocessing",
            page="Image Preprocessing",
            key="segmentation_preprocess_action",
            primary=True,
        )
        return

    if segmentation_bundle is None:
        empty_state(
            "Segmentation model not available",
            "No trained checkpoint was successfully loaded. This workspace will not invent a "
            "tumor mask, display a fake tumor region, or claim a model prediction.",
            icon_name="scan",
        )
        with st.expander("What is required to enable segmentation"):
            st.code(TRAINING_GUIDE, language="text")
        st.subheader("Optional non-clinical demonstration")
        info_panel(
            "Demonstration only",
            "This highlight is an intensity threshold with morphology from preprocessing. "
            "It is not a model, not a tumor mask, and not clinically meaningful.",
        )
        if st.checkbox("Show non-clinical demonstration highlight", key="demo_highlight_toggle"):
            highlight = demo_heuristic_highlight(result.enhanced8)
            st.session_state.demo_highlight = highlight
            mask = _mask_for_display(highlight, result.enhanced8.shape)
            demo_cols = st.columns(4)
            with demo_cols[0]:
                image_panel("Original", result.original_gray8)
            with demo_cols[1]:
                image_panel("Processed", result.enhanced8)
            with demo_cols[2]:
                image_panel("Threshold highlight", mask, "NOT a segmentation model.")
            with demo_cols[3]:
                image_panel(
                    "Demo overlay",
                    create_overlay(result.enhanced8, mask, (255, 220, 60), 0.35),
                    "NOT a tumor region.",
                )
        else:
            st.session_state.demo_highlight = None
        return

    controls_col, info_col = st.columns([1.2, 1.8])
    with controls_col:
        st.markdown('<div class="med-card"><div class="med-card-title">Inference controls</div>', unsafe_allow_html=True)
        threshold = st.slider(
            "Segmentation threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(config.segmentation_threshold),
            step=0.05,
        )
        alpha = st.slider("Overlay opacity", min_value=0.15, max_value=0.85, value=0.45, step=0.05)
        run = st.button("Run trained segmentation model", key="run_segmentation", type="primary")
        st.markdown("</div>", unsafe_allow_html=True)
    with info_col:
        info_panel(
            "Experimental output",
            "Any displayed region is a research-model prediction. It is not a clinical "
            "finding and must not be used for diagnosis or treatment.",
        )

    if run:
        try:
            st.session_state.segmentation_prediction = predict_segmentation(
                segmentation_bundle, result.original_gray8, threshold
            )
        except PredictionError as exc:
            error_panel(str(exc))

    prediction = st.session_state.segmentation_prediction
    if prediction is None:
        empty_state(
            "No prediction yet",
            "Adjust the threshold if needed and run the loaded checkpoint to generate a result.",
            icon_name="scan",
        )
        return

    mask = _mask_for_display(prediction.mask, result.enhanced8.shape)
    overlay = create_overlay(result.enhanced8, mask, (255, 70, 70), alpha)
    result_cols = st.columns(4)
    with result_cols[0]:
        image_panel("Original MRI", result.original_gray8)
    with result_cols[1]:
        image_panel("Predicted region mask", np.where(mask, 255, 0).astype(np.uint8), "Binary model output.")
    with result_cols[2]:
        image_panel("Predicted region overlay", overlay, "Legend: red overlay = model-selected pixels.")
    with result_cols[3]:
        st.markdown(
            f'<div class="med-image-card"><div class="med-image-title">Segmentation visualization</div>',
            unsafe_allow_html=True,
        )
        st.pyplot(
            make_analysis_figure(result, mask, "Predicted region", "Research model overlay", alpha=alpha),
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    st.caption(
        f"Selected area fraction: {100.0 * float(mask.mean()):.2f}% at threshold "
        f"{prediction.threshold:.2f}. This is not a clinical finding."
    )


def render_classification(
    config: AppConfig,
    classification_bundle: ModelBundle | None,
    classification_error: str | None,
) -> None:
    state, detail = model_status(classification_bundle, classification_error)
    st.markdown(status_badge_html(f"Classification model: {detail}", state), unsafe_allow_html=True)
    if classification_error:
        error_panel(classification_error)

    result = st.session_state.preprocessed
    if result is None:
        empty_state(
            "Preprocessed image required",
            "Upload and preprocess an MRI slice before running classification.",
            icon_name="image",
            action_label="Go to preprocessing",
            page="Image Preprocessing",
            key="classification_preprocess_action",
            primary=True,
        )
        return

    preview_col, result_col = st.columns([1, 1.4])
    with preview_col:
        image_panel("Uploaded image", result.original_gray8, "Grayscale MRI slice used for inference.")

    if classification_bundle is None:
        with result_col:
            empty_state(
                "Classification model not available",
                "No trained classifier was successfully loaded. Predicted classes and confidence "
                "values are shown only when an actual checkpoint produces them.",
                icon_name="tag",
            )
            with st.expander("What is required to enable classification"):
                st.code(TRAINING_GUIDE, language="text")
        return

    with result_col:
        st.markdown(
            '<div class="med-card"><div class="med-card-title">Checkpoint labels</div>'
            + status_rows(
                [
                    ("Classes", ", ".join(classification_bundle.class_names)),
                    ("Input size", f"{classification_bundle.input_size} px"),
                    ("Normalization", classification_bundle.normalization),
                ]
            )
            + "</div>",
            unsafe_allow_html=True,
        )
        if st.button("Run trained classifier", key="run_classification", type="primary"):
            try:
                st.session_state.classification_prediction = predict_classification(
                    classification_bundle, result.original_gray8
                )
            except PredictionError as exc:
                error_panel(str(exc))

    prediction = st.session_state.classification_prediction
    if prediction is None:
        with result_col:
            empty_state(
                "No prediction yet",
                "Run the loaded classifier to display genuine experimental output.",
                icon_name="tag",
            )
        return

    metric_cols = st.columns(2)
    with metric_cols[0]:
        metric_card("Experimental class", prediction.class_name, "Dataset label from checkpoint")
    with metric_cols[1]:
        metric_card(
            "Model confidence",
            f"{prediction.confidence * 100:.1f}%",
            "Reported by the trained model",
        )
    st.pyplot(
        make_probability_figure(
            list(prediction.class_names), np.array(prediction.probabilities)
        ),
        use_container_width=True,
    )
    info_panel(
        "Interpretation",
        "These labels come from the training dataset only. They are experimental outputs and "
        "are not medical diagnoses.",
    )


def render_evaluation(
    config: AppConfig,
    segmentation_bundle: ModelBundle | None,
    classification_bundle: ModelBundle | None,
) -> None:
    st.subheader("Metric reference")
    reference_cols = st.columns(3)
    with reference_cols[0]:
        metric_card("Accuracy", "Correct / total", "Classification")
        metric_card("Precision", "TP / (TP + FP)", "Classification and segmentation")
    with reference_cols[1]:
        metric_card("Recall", "TP / (TP + FN)", "Classification and segmentation")
        metric_card("F1-score", "2PR / (P + R)", "Harmonic mean")
    with reference_cols[2]:
        metric_card("Dice", "2TP / (2TP + FP + FN)", "Segmentation overlap")
        metric_card("IoU", "TP / (TP + FP + FN)", "Segmentation overlap")

    metrics: dict[str, object] | None = None
    source = ""
    report: dict[str, object] | None = None
    report_path, report = _load_latest_report()
    if report is not None and report_path is not None:
        metrics = {key: value for key, value in report["metrics"].items() if key in METRIC_LABELS}
        source = f"Loaded from {report_path.relative_to(PROJECT_ROOT)}"

    result = st.session_state.preprocessed
    prediction = st.session_state.segmentation_prediction
    if result is not None and prediction is not None:
        st.subheader("Single-image segmentation check")
        info_panel(
            "Ground truth required",
            "Upload a matching mask to calculate Dice, IoU, precision, recall and F1 for the "
            "current model output.",
        )
        truth_upload = st.file_uploader(
            "Ground-truth mask for current prediction",
            type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
            key="eval_truth_mask",
        )
        if truth_upload is not None:
            try:
                truth = validate_upload(truth_upload.getvalue(), truth_upload.name, config)
            except InvalidImageError as exc:
                error_panel(str(exc))
            else:
                target = _mask_for_display(
                    prepare_mask(truth.gray8, result.enhanced8.shape[0]),
                    result.enhanced8.shape,
                )
                mask = _mask_for_display(prediction.mask, result.enhanced8.shape)
                single = evaluate_segmentation(mask, target).as_dict()
                metrics = {key: value for key, value in single.items() if key in METRIC_LABELS}
                source = "Current prediction and uploaded ground-truth mask"

    st.subheader("Measured results")
    if not metrics:
        empty_state(
            "No genuine evaluation data available",
            "Metrics appear only after a trained model is evaluated with ground truth. "
            "Generate a JSON report with `python -m src.evaluate` under reports/, or upload a "
            "ground-truth mask for a current segmentation prediction.",
            icon_name="chart",
        )
    else:
        info_panel("Metric source", source)
        _render_metric_grid(metrics)
        normalized = {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if normalized:
            st.pyplot(make_metric_bar_figure(normalized), use_container_width=True)

    if report is not None and "confusion_matrix" in report:
        st.subheader("Classification confusion matrix")
        labels = report.get("labels", [])
        matrix = report["confusion_matrix"]
        if isinstance(labels, list) and isinstance(matrix, list):
            st.table(
                {
                    "Actual \\ Predicted": labels,
                    **{
                        str(label): [row[index] for row in matrix]
                        for index, label in enumerate(labels)
                    },
                }
            )

    classification_prediction = st.session_state.classification_prediction
    if classification_prediction is not None:
        st.subheader("Single-image label check")
        truth_label = st.selectbox(
            "Optional ground-truth label",
            options=["Not supplied", *classification_prediction.class_names],
            key="eval_truth_label",
        )
        if truth_label != "Not supplied":
            agreement = truth_label == classification_prediction.class_name
            metric_card("Label agreement", "Yes" if agreement else "No", "Single image only")
            info_panel(
                "Aggregate metrics",
                "Accuracy, precision, recall and F1 over a dataset require "
                "`python -m src.evaluate` with labels for every sample.",
            )

    st.subheader("Local evaluation reports")
    reports = local_report_files()
    if reports:
        for path in reports[:5]:
            st.write(f"`{path.relative_to(PROJECT_ROOT)}`")
    else:
        info_panel("No reports found", "No JSON evaluation reports were detected under reports/.")

    with st.expander("Evaluation commands"):
        st.code(TRAINING_GUIDE, language="text")


def render_about(config: AppConfig) -> None:
    st.markdown(
        f'<div class="med-error"><strong>Disclaimer</strong><br>{DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )
    st.subheader("Project overview")
    st.write(
        "MEDVISION AI is a Streamlit research dashboard for exploring 2D MRI preprocessing, "
        "model-assisted segmentation experiments, classification outputs and evaluation. It "
        "contains no dataset and no pretrained weights by default."
    )

    overview_cols = st.columns(2)
    with overview_cols[0]:
        st.markdown(
            '<div class="med-card"><div class="med-card-title">Research objectives</div>'
            '<div class="med-card-text">Demonstrate a transparent image-analysis workflow, '
            "separate genuine model output from deterministic demonstrations, and calculate "
            "metrics only when ground truth is available.</div></div>",
            unsafe_allow_html=True,
        )
    with overview_cols[1]:
        st.markdown(
            '<div class="med-card"><div class="med-card-title">Technology stack</div>'
            '<div class="med-card-text">Python, Streamlit, PyTorch, OpenCV, NumPy, Matplotlib '
            "and Pillow. No new UI dependency was introduced.</div></div>",
            unsafe_allow_html=True,
        )

    st.subheader("Processing workflow")
    st.markdown(
        '<div class="med-flow">'
        + _flow_step("Upload", "Validate file type, size and dimensions.")
        + '<div class="med-flow-arrow">&#8594;</div>'
        + _flow_step("Preprocess", "Convert, resize, denoise, enhance and normalize.")
        + '<div class="med-flow-arrow">&#8594;</div>'
        + _flow_step("Inference", "Run a locally trained checkpoint.", True)
        + '<div class="med-flow-arrow">&#8594;</div>'
        + _flow_step("Evaluate", "Use ground truth for metrics.")
        + "</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Model architecture")
    arch_cols = st.columns(2)
    with arch_cols[0]:
        st.markdown(
            '<div class="med-card"><div class="med-card-title">Segmentation</div>'
            '<div class="med-card-text">Binary U-Net with configurable depth and base channels. '
            "Sigmoid probability maps are thresholded into masks only by a loaded checkpoint.</div></div>",
            unsafe_allow_html=True,
        )
    with arch_cols[1]:
        st.markdown(
            '<div class="med-card"><div class="med-card-title">Classification</div>'
            '<div class="med-card-text">Compact CNN with batch normalization, pooling and a '
            "linear head. Class names come directly from checkpoint metadata.</div></div>",
            unsafe_allow_html=True,
        )

    st.subheader("Dataset requirements")
    dataset_title, dataset_detail = dataset_summary()
    st.markdown(
        '<div class="med-card">'
        + status_rows(
            [
                ("Local dataset", f"{dataset_title} — {dataset_detail}"),
                ("Accepted formats", "PNG, JPEG, TIFF, BMP 2D slices"),
                ("Recommended sources", "LGG MRI Segmentation (Kaggle), BraTS via CBICA"),
                ("Licensing", "Obtain and accept dataset terms before use"),
                ("Segmentation checkpoint", config.segmentation_model),
                ("Classification checkpoint", config.classification_model),
            ]
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    st.subheader("Current limitations")
    st.markdown(
        "- 2D slices only; no DICOM or 3D NIfTI inference in the dashboard.\n"
        "- Resizing may alter aspect ratio.\n"
        "- No trained model means no genuine segmentation or classification output.\n"
        "- Single-image metrics are descriptive, not aggregate performance.\n"
        "- Results are not clinically validated."
    )

    st.subheader("Ethical considerations")
    info_panel(
        "Responsible research use",
        "Respect dataset licenses, avoid identifiable patient data, and keep model outputs "
        "within an appropriately governed research setting. Do not present experimental "
        "output as medical advice or diagnosis.",
    )


def main() -> None:
    st.set_page_config(
        page_title="MEDVISION AI | Medical Image Analysis Research Platform",
        layout="wide",
    )
    inject_css()
    initialize_state()
    config = cached_config()
    segmentation_bundle, segmentation_error = try_load_model(config.segmentation_model)
    classification_bundle, classification_error = try_load_model(config.classification_model)
    active_bundle = segmentation_bundle or classification_bundle
    page = current_page()

    seg_state, seg_detail = model_status(segmentation_bundle, segmentation_error)
    cls_state, cls_detail = model_status(classification_bundle, classification_error)
    badges = [
        status_badge_html("Research prototype", "warning"),
        status_badge_html(f"Segmentation: {seg_detail}", seg_state),
        status_badge_html(f"Classifier: {cls_detail}", cls_state),
        status_badge_html("Application online", "success"),
    ]
    render_sidebar(
        page,
        status_badge_html(f"Segmentation: {seg_detail}", seg_state),
        status_badge_html(f"Classifier: {cls_detail}", cls_state),
        cached_device_text(),
    )
    render_header(page, PAGE_SUBTITLES[page], badges)

    if page == "Dashboard":
        render_dashboard(
            config,
            segmentation_bundle,
            classification_bundle,
            segmentation_error,
            classification_error,
        )
    elif page == "Upload MRI":
        render_upload(config)
    elif page == "Image Preprocessing":
        render_preprocessing(config, active_bundle)
    elif page == "Segmentation Analysis":
        render_segmentation(config, segmentation_bundle, segmentation_error)
    elif page == "Classification":
        render_classification(config, classification_bundle, classification_error)
    elif page == "Model Evaluation":
        render_evaluation(config, segmentation_bundle, classification_bundle)
    else:
        render_about(config)

    render_footer()


if __name__ == "__main__":
    main()
