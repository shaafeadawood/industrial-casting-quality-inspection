# Model artifacts

The selected EfficientNetB0 export, fallback weights, source `model_info.json`
and normalized `model_manifest.json` live here.

The `.keras` and `.h5` binaries are tracked through Git LFS. Runtime selection,
input shape, grayscale mode, classes and threshold are verified against
`model_info.json` rather than hard-coded in the interface.
