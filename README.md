# FoundryVision AI

FoundryVision AI is a premium, local-first Streamlit workspace for an industrial
casting defect classification research project. The application integrates the
completed EfficientNetB0 export, measured four-model results and notebook-rendered
evidence.

The application never fabricates predictions or model metrics.
Missing artifacts produce explicit, useful empty states instead of runtime
failures or demonstration values that could be mistaken for evidence.

## Application capabilities

- Cinematic overview built from the supplied local industrial imagery.
- Live image upload with original and deterministic model-ready previews.
- Architecture selection for Basic CNN, Improved CNN, MobileNetV2 and
  EfficientNetB0.
- TensorFlow 2.22 inference with validated model metadata and an exact,
  weights-based fallback for safely handling serialized Lambda layers.
- Interactive Plotly surfaces for measured classification metrics, confusion
  matrices, missed defects and model complexity.
- Concise leakage-aware methodology from partitioning to model selection.
- Responsive custom Streamlit styling with no external image, font or icon
  dependencies.

## Start the application

Python 3.13 is the verified runtime for the pinned TensorFlow 2.22 environment.
Run commands from the repository root so local and Community Cloud paths resolve
identically.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.headless true
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`.

Open `http://localhost:8501` if Streamlit does not open a browser automatically.

## Model integration

`models/model_info.json` is the runtime source of truth for the selected
architecture, input size, color mode, class order, threshold and parameter
count. `models/model_manifest.json` maps it to local artifacts.

```json
{
  "models": [
    {
      "name": "EfficientNetB0",
      "path": "best_model.keras",
      "weights_path": "best_model.weights.h5",
      "input_size": [128, 128],
      "class_names": ["Defective", "Non-defective"],
      "color_mode": "grayscale",
      "preprocessing": "scale_0_1",
      "threshold": 0.5,
      "loader": "efficientnet_b0_grayscale"
    }
  ]
}
```

Supported preprocessing values are:

- `scale_0_1` — converts RGB pixels from 0–255 to 0–1.
- `scale_minus1_1` — converts RGB pixels to -1–1.
- `none` — leaves float RGB pixels in the 0–255 range.

The notebook contract is grayscale conversion, 128 × 128 stretch resize,
0–1 normalization and a sigmoid where class 1 is `Non-defective`. The model
internally converts grayscale to RGB and restores the 0–255 EfficientNet range.

## Evaluation artifact contracts

### `artifacts/model_metrics.csv`

Required columns:

```text
model,accuracy,precision,recall,f1_score
```

Optional measured fields activate additional views:

```text
parameters,inference_ms,false_negatives
```

Scores may be expressed consistently as either 0–1 fractions or percentages.

### `artifacts/confusion_matrices.json`

```json
{
  "EfficientNetB0": {
    "labels": ["ok", "defective"],
    "matrix": [[0, 0], [0, 0]]
  }
}
```

Replace the illustrated zeros with exported integer counts; do not retain the
example as a research result.

## Validation

```bash
python -m unittest discover -s tests -v
python -m compileall app.py components services tests
```

## Streamlit Community Cloud deployment

The repository is self-contained and does not require secrets, external model
downloads or system packages. Community Cloud clones Git LFS objects and serves
the committed `static/` directory through the checked-in Streamlit configuration.

Use these deployment settings:

```text
Repository: shaafeadawood/industrial-casting-quality-inspection
Branch: main
Entrypoint: app.py
Python: 3.13
Secrets: none
```

Community Cloud runs the equivalent of `streamlit run app.py` from the repository
root. The single root `requirements.txt` contains the complete, exact Python
dependency set, including TensorFlow for CPU inference. No `packages.txt` is
needed.

## Project structure

```text
app.py                    Streamlit entry point and page renderers
assets/                   Supplied local visual assets
components/ui.py          Visual system and reusable UI primitives
services/artifacts.py     Validated evaluation artifact readers
services/inference.py     Manifest-backed Keras inference service
artifacts/                Export destination for evaluation evidence
models/                   Export destination for trained Keras models
notebooks/                Completed Colab research notebook
tests/                    Fast foundation checks
static/media/             Optimized hero and carousel media served by Streamlit
```

## Git and data hygiene

Large model files are tracked through Git LFS. Reviewable CSV, JSON and PNG
evidence exports are committed normally.
Never commit `.streamlit/secrets.toml` or local virtual environments.
