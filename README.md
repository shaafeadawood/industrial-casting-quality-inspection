# FoundryVision AI

FoundryVision AI is a premium, local-first Streamlit workspace for an industrial
casting defect classification research project. Phase 1 provides the complete
interface, artifact contracts and safe inference foundation while the trained
models and evaluation exports are being finalized.

The application never fabricates predictions, metrics or literature results.
Missing artifacts produce explicit, useful empty states instead of runtime
failures or demonstration values that could be mistaken for evidence.

## Phase 1 capabilities

- Cinematic overview built from the supplied local industrial imagery.
- Live image upload with original and deterministic model-ready previews.
- Architecture selection for Basic CNN, Improved CNN, MobileNetV2 and
  EfficientNetB0.
- Lazy TensorFlow loading, validated model metadata and safe missing-model
  behavior.
- Interactive Plotly surfaces for measured classification metrics, confusion
  matrices, missed defects and model complexity.
- Source-aware literature versus experiment comparison.
- Complete leakage-aware methodology from partitioning to model selection.
- Responsive custom Streamlit styling with no external image, font or icon
  dependencies.

## Start the application

Python 3.10–3.13 is recommended. The UI can run without TensorFlow until a model
artifact is ready.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` if Streamlit does not open a browser automatically.

When Keras model artifacts are ready, install the optional inference layer:

```powershell
python -m pip install -r requirements-model.txt
```

## Model integration

Place exported `.keras` files in `models/` and create
`models/model_manifest.json`. Paths are resolved inside `models/` and cannot
escape that directory.

```json
{
  "models": [
    {
      "name": "EfficientNetB0",
      "path": "efficientnetb0.keras",
      "input_size": [224, 224],
      "class_names": ["ok", "defective"],
      "preprocessing": "scale_0_1"
    }
  ]
}
```

Supported preprocessing values are:

- `scale_0_1` — converts RGB pixels from 0–255 to 0–1.
- `scale_minus1_1` — converts RGB pixels to -1–1.
- `none` — leaves float RGB pixels in the 0–255 range.

The manifest must match the exact preprocessing and class order used during
training. A one-output sigmoid model requires exactly two class names; a
multi-output model requires one class name per output value.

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

### `artifacts/research_benchmarks.csv`

Required columns:

```text
source,year,model,dataset,result_type
```

Include at least one of `accuracy`, `precision`, `recall` or `f1_score`.
`result_type` must be `literature` or `experiment`. An optional `url` column can
retain the source location for auditability.

## Validation

```powershell
python -m unittest discover -s tests -v
python -m compileall app.py components services tests
```

## Project structure

```text
app.py                    Streamlit entry point and page renderers
assets/                   Supplied local visual assets
components/ui.py          Visual system and reusable UI primitives
services/artifacts.py     Validated evaluation artifact readers
services/inference.py     Manifest-backed Keras inference service
artifacts/                Export destination for evaluation evidence
models/                   Export destination for trained Keras models
tests/                    Fast foundation checks
```

## Git and data hygiene

Large model files and generated binary evaluation artifacts are ignored by Git.
Small, reviewable CSV and JSON evidence exports can be committed when verified.
Never commit `.streamlit/secrets.toml` or local virtual environments.
