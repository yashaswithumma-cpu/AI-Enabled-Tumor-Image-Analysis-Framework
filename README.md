# AI-Enabled Tumor Reduction Framework

## Educational research prototype

This repository is a **research and education prototype** for 2D MRI image analysis. It **does not** reduce tumors physically, diagnose patients, recommend treatments, or replace medical professionals. Any model output is experimental and must not be used for clinical decisions.

## Initial project status

The workspace was empty at the start of this work: no existing source code, dataset, pretrained weights, or configuration were present. No ML framework was installed. PyTorch was selected because no framework needed preserving, and a CPU-only PyTorch wheel is available for the installed Python version.

No accuracy, Dice score, or clinical validation is claimed. No model weights or dataset are bundled with this repository.

## Objectives

- Upload and validate 2D MRI slices without writing patient images to disk.
- Apply documented preprocessing: grayscale conversion, resizing, denoising, CLAHE contrast enhancement, and normalization.
- Visualize original and preprocessed images.
- Run a locally trained PyTorch segmentation or classification checkpoint when one is supplied.
- Compute metrics only when ground-truth masks or labels are available.
- Clearly separate trained-model output from a non-clinical deterministic demonstration.

## Architecture

```text
app.py                     Streamlit route controller and dashboard pages
src/
  ui/components.py         Reusable cards, badges, panels and empty states
  ui/navigation.py         Query-parameter navigation and page metadata
  ui/icons.py              Inline Lucide-style SVG icons
  ui/theme.py              CSS injector
  ui/styles.css            Organized responsive design system
  config.py                JSON-backed configuration
  validation.py            Upload validation and safe in-memory decoding
  preprocessing.py         Image conversion, denoising, contrast, normalization
  models/unet.py           Binary U-Net for segmentation
  models/classifier.py     Small CNN for dataset-label classification
  model_loader.py          Checkpoint validation and model loading
  dataset.py               PyTorch datasets for local research data
  losses.py                BCE + soft Dice loss
  train.py                 Reproducible local training CLI
  prediction.py            Inference wrappers
  evaluation.py            Accuracy, precision, recall, F1, Dice, IoU
  evaluate.py              Held-out dataset evaluation CLI
  visualization.py         Matplotlib figures and overlays
  errors.py                Domain-specific exceptions
tests/                     Pytest suite
scripts/                   Optional licensed NIfTI-to-PNG conversion helper
config/                    Default and example configuration files
```

Uploaded images remain in Streamlit session memory. The application does not save uploads to the project directory.

## Installation

Python 3.10+ is recommended. On Windows with Python 3.13:

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python -m pip install -r requirements.txt
```

For environments that already provide PyTorch, install the remaining dependencies only:

```powershell
.\.venv\Scripts\python -m pip install numpy Pillow opencv-python-headless matplotlib streamlit pytest
```

Run the interface:

```powershell
.\.venv\Scripts\python -m streamlit run app.py
```

## Interface design

The dashboard uses a dark navy sidebar, teal/cyan accents, card-based layouts, inline SVG icons, and an organized CSS design system in `src/ui/styles.css`. Navigation uses Streamlit query parameters, so every menu item and action button performs a real page change.

Sections: Dashboard, Upload MRI, Image Preprocessing, Segmentation Analysis, Classification, Model Evaluation, and About & Limitations.

- Model status badges are shown only when a checkpoint is successfully loaded.
- Segmentation and classification pages display professional empty states when weights are unavailable.
- The optional intensity-threshold highlight is explicitly labeled as a non-clinical demonstration, not a model output.
- Model Evaluation reads genuine JSON reports produced by `src.evaluate` or computes single-image segmentation metrics only after a ground-truth mask is supplied.
- Layouts stack on narrow screens through responsive CSS while preserving native Streamlit controls.

No new dependency was added for the redesign.

## Dataset requirements

No dataset is included. Obtain research data yourself and review its license, citation requirements, and research-use restrictions before use.

Suitable public research sources include:

- **LGG Brain MRI Segmentation** on Kaggle, commonly indexed as `lgg-mri-segmentation`. It provides 2D MRI slices and annotated masks. Review the Kaggle dataset page for its current license and citation terms.
- **BraTS** via the CBICA imaging portal. Access requires registration and acceptance of BraTS research-use terms. Do not redistribute data outside those terms.

This prototype consumes 2D PNG/JPEG/TIFF/BMP slices. For BraTS-style NIfTI volumes, an optional converter is provided:

```powershell
.\.venv\Scripts\python -m pip install nibabel
.\.venv\Scripts\python scripts/prepare_brats_slices.py --case-dir path/to/case --output-root data/segmentation --split train --confirm-research-use
```

The converter requires explicit confirmation of license acceptance and skips slices with empty masks by default. Verify image/mask alignment before training.

### Segmentation layout

```text
data/segmentation/train/images/CASE_001.png
data/segmentation/train/masks/CASE_001_mask.png
data/segmentation/val/images/CASE_002.png
data/segmentation/val/masks/CASE_002_mask.png
```

Image and mask stems must match, or the mask stem may add `_mask`, `-mask`, `_label`, or `label_`.

### Classification layout

```text
data/classification/train/<class_name>/*.png
data/classification/val/<class_name>/*.png
data/classification/labels.json
```

See `config/labels.example.json`. Replace placeholder labels with the exact labels used by the dataset. The app displays only labels stored in the trained checkpoint.

## Model details

- **Segmentation**: compact binary U-Net. Default configuration uses 4 encoder levels and 16 base channels; input size is defined by configuration/checkpoint. Output is a sigmoid probability map thresholded to produce a region mask.
- **Classification**: small CNN with batch normalization, max pooling, global average pooling, dropout, and a linear head. Number of classes and class names come from the training data/checkpoint.
- **Checkpoints**: `.pt` files created by `src/train.py`, containing model state, architecture metadata, preprocessing metadata, labels, and measured validation metrics only.
- No random, downloaded, or fabricated model is used for predictions. If no checkpoint exists, the app states that model output is unavailable.

## Training

Segmentation:

```powershell
.\.venv\Scripts\python -m src.train --task segmentation --train-images data/segmentation/train/images --train-masks data/segmentation/train/masks --val-images data/segmentation/val/images --val-masks data/segmentation/val/masks --output models/segmentation_unet.pt --epochs 10 --batch-size 4 --image-size 256 --base-channels 16 --depth 4 --seed 42
```

Classification:

```powershell
.\.venv\Scripts\python -m src.train --task classification --train-dir data/classification/train --val-dir data/classification/val --labels-file data/classification/labels.json --output models/classification_cnn.pt --epochs 10 --batch-size 4 --image-size 256 --seed 42
```

Training uses BCE + soft Dice loss for segmentation and cross-entropy for classification. Validation metrics are computed only if a validation set is supplied. Training results are not clinical validation.

Update `config/default_config.json` with checkpoint paths and restart Streamlit after training.

## Prediction and visualization

1. Open the **Upload image** section and select a 2D MRI slice.
2. Open **Preprocessing** and adjust denoising, CLAHE, and normalization. Size and normalization lock to checkpoint metadata when a checkpoint is loaded.
3. Open **Analysis and segmentation** and run the trained segmentation model and/or classifier.
4. Open **Visualization results** for original, preprocessed, mask, overlay, and model output panels.
5. Optionally upload a ground-truth mask or label to examine metrics for that image.

If no checkpoint is available, an **optional deterministic demonstration highlight** can be enabled. It is generated by an intensity threshold and morphology only, is explicitly labeled as not a model, and must not be interpreted as tumor tissue.

## Evaluation

Aggregate evaluation must be run on held-out data with ground truth.

Segmentation:

```powershell
.\.venv\Scripts\python -m src.evaluate --model models/segmentation_unet.pt --images data/segmentation/val/images --masks data/segmentation/val/masks --output reports/segmentation_metrics.json
```

Classification using class folders:

```powershell
.\.venv\Scripts\python -m src.evaluate --model models/classification_cnn.pt --data-dir data/classification/val --output reports/classification_metrics.json
```

Classification using a CSV with `path,label` columns:

```powershell
.\.venv\Scripts\python -m src.evaluate --model models/classification_cnn.pt --csv data/classification/val_labels.csv --output reports/classification_metrics.json
```

Metrics:

- Accuracy: correct predictions / all predictions.
- Precision: TP / (TP + FP).
- Recall: TP / (TP + FN).
- F1: harmonic mean of precision and recall.
- Dice: 2TP / (2TP + FP + FN).
- IoU: TP / (TP + FP + FN).

Classification reports include per-class precision, recall, F1, support, macro averages, and a confusion matrix. Metrics are omitted when ground truth is not supplied.

## Testing

```powershell
.\.venv\Scripts\python -m pytest -q
```

Current result: **43 tests passed**.

Coverage includes upload validation, corrupted/invalid files, preprocessing operations, metric calculations, visualization figures, checkpoint loading and rejection, prediction pipelines, training smoke tests, evaluation CLI smoke tests, configuration handling, app import, UI helpers, navigation slugs and the metric chart.

Additional verification performed after the UI redesign:

- Python compile check passed for `app.py`, `src`, `scripts` and `tests`.
- Streamlit headless startup passed.
- All seven navigation routes ran without exceptions through `streamlit.testing.v1.AppTest`.
- AppTest upload and preprocessing flow passed.
- Segmentation, classification and evaluation empty states were confirmed when weights and ground truth are unavailable.

Tests that cannot be performed without real data or trained weights:

- Clinical or research performance of a real model.
- Real BraTS/LGG dataset integrity and licensing verification.
- DICOM, 3D volume, or multi-modal MRI inference.
- Any claim of diagnostic accuracy, safety, or effectiveness.

## Limitations

- 2D slices only; no DICOM or 3D NIfTI inference in the app.
- Resizing may change aspect ratio.
- Models are only as reliable as their dataset, labels, and validation protocol.
- Ground-truth masks used in training may contain annotation variability.
- The classifier reports dataset labels, not medical conclusions.
- Single-image metrics are descriptive only; aggregate evaluation requires a held-out dataset.
- No trained model means no segmentation mask or classification is produced.
- Responsive behavior relies on Streamlit's native layout plus CSS media queries; very small screens still use Streamlit's collapsible sidebar.
- Streamlit 1.67 emits a deprecation notice for `use_container_width`; it was retained for compatibility with the existing `streamlit>=1.30` requirement.
- This software is not a medical device and is not clinically validated.

## Ethical and medical disclaimer

Do not use this prototype to diagnose, treat, triage, or counsel patients. Do not upload personally identifiable medical data. Dataset licenses and research-use agreements must be respected. All outputs are experimental research outputs and require review by qualified professionals in an appropriately governed setting.
