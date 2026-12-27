"""FoundryVision AI — industrial casting inspection research application."""

from __future__ import annotations

from html import escape
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, UnidentifiedImageError

from components.ui import (
    artifact_status,
    empty_state,
    hero,
    inject_styles,
    media_carousel,
    page_header,
    section_title,
    sidebar_brand,
    sidebar_footer,
)
from services.artifacts import (
    load_confusion_matrices,
    load_model_metrics,
)
from services.inference import InferenceUnavailable, load_registry, predict, prepare_preview


PAGES = ("Live Inspection", "Overview", "Model Analytics", "Methodology")
PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


st.set_page_config(
    page_title="FoundryVision AI",
    page_icon="assets/favicon.png",
    layout="wide",
    initial_sidebar_state="auto",
)
inject_styles()


def switch_page(page: str) -> None:
    st.session_state.page = page


def plot_layout(fig: go.Figure, *, height: int = 410) -> go.Figure:
    """Apply the restrained industrial chart treatment."""
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=82, b=26),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,18,19,.82)",
        font=dict(family="Segoe UI Variable, Segoe UI, Arial", color="#c7c9c6", size=14),
        title=dict(font=dict(color="#efede7", size=19), y=0.98, x=0.01, xanchor="left"),
        legend=dict(orientation="h", yanchor="bottom", y=1.12, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="#111516", bordercolor="#c87932", font_color="#f1efe9", font_size=13),
        hovermode="closest",
    )
    fig.update_xaxes(gridcolor="rgba(224,220,210,.07)", linecolor="rgba(224,220,210,.14)")
    fig.update_yaxes(gridcolor="rgba(224,220,210,.07)", linecolor="rgba(224,220,210,.14)")
    return fig


def render_overview() -> None:
    hero()
    cta, note = st.columns([1, 2.6], vertical_alignment="center")
    with cta:
        st.button(
            "Start live inspection",
            type="primary",
            width="stretch",
            on_click=switch_page,
            args=("Live Inspection",),
        )
    with note:
        st.caption("Verified model inference and measured evaluation evidence, available entirely offline.")

    st.markdown(
        """
        <div class="fv-spec-row fv-scroll-reveal">
            <div class="fv-spec"><strong>Four architectures</strong><span>Basic CNN, Improved CNN, MobileNetV2 and EfficientNetB0</span></div>
            <div class="fv-spec"><strong>Measured and local</strong><span>Notebook-exported evidence and model execution remain available offline</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    section_title(
        "Built for the inspection line",
        "From automotive assembly to optical verification, the interface stays grounded in real manufacturing environments.",
    )
    media_carousel()


def render_live_inspection() -> None:
    page_header(
        "Live Inspection",
        "Upload a casting image. Review its classification, confidence and measured inference time locally.",
        "Inspection workspace",
        compact=True,
    )
    registry, registry_error = load_registry()

    controls, state = st.columns([1.4, 1], gap="large", vertical_alignment="bottom")
    model_names = tuple(registry)
    active_index = next((index for index, name in enumerate(model_names) if registry[name].active), 0)
    with controls:
        selected_name = st.selectbox("Selected architecture", model_names, index=active_index)
    spec = registry[selected_name]
    with state:
        if spec.artifact_ready:
            artifact_status(True, f"{selected_name} artifact ready")
        else:
            artifact_status(False, f"{selected_name} · awaiting trained artifact")

    if registry_error and "Awaiting" not in registry_error:
        st.warning(registry_error)

    st.markdown("<div class='fv-inspection-rule'></div>", unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Casting image",
        type=("png", "jpg", "jpeg", "bmp", "tif", "tiff"),
        help="Accepted formats: PNG, JPEG, BMP and TIFF. Maximum upload size: 20 MB.",
    )

    image: Image.Image | None = None
    if uploaded is not None:
        try:
            image = Image.open(uploaded)
            image.load()
        except (UnidentifiedImageError, OSError):
            st.error("This file could not be decoded as a supported image.")

    inspect_col, info_col = st.columns([1, 2.25], gap="large", vertical_alignment="center")
    with inspect_col:
        inspect = st.button(
            "Inspect casting",
            type="primary",
            width="stretch",
            disabled=image is None,
        )
    with info_col:
        if spec.path is None:
            runtime_note = "Connect this architecture in models/model_manifest.json to enable inference."
        elif not spec.artifact_ready:
            runtime_note = "Manifest connected; awaiting the configured model or weights artifact."
        else:
            runtime_note = (
                f"Ready to run {selected_name} locally at threshold {spec.threshold:.2f}. "
                "No image data leaves this application."
            )
        st.markdown(f'<div class="fv-runtime-note">{escape(runtime_note)}</div>', unsafe_allow_html=True)

    st.markdown("<div class='fv-output-title'><span>Inspection output</span><small>Real model inference only</small></div>", unsafe_allow_html=True)
    if inspect and image is not None:
        try:
            with st.spinner(f"Running {selected_name} inspection…"):
                result = predict(image, spec)
            result_tone = "defect" if result.label.lower().startswith("defect") else "clear"
            st.markdown(f"""
                <div class="fv-result {result_tone} fv-reveal">
                    <div class="fv-result-main">
                        <div class="fv-result-label">Predicted class</div>
                        <div class="fv-result-value">{escape(result.label)}</div>
                    </div>
                    <div class="fv-result-stat"><span>Confidence</span><strong>{result.confidence:.2%}</strong></div>
                    <div class="fv-result-stat"><span>Inference</span><strong>{result.inference_ms / 1000:.2f} s</strong></div>
                    <div class="fv-result-stat"><span>Architecture</span><strong>{escape(selected_name)}</strong></div>
                </div>
                <div class="fv-confidence-track"><span style="width:{result.confidence * 100:.2f}%"></span></div>
                """, unsafe_allow_html=True)
            probability_frame = pd.DataFrame(
                {"class": list(result.probabilities), "probability": list(result.probabilities.values())}
            )
            probability_chart = px.bar(
                probability_frame,
                x="probability",
                y="class",
                orientation="h",
                color_discrete_sequence=["#c87932"],
                title="Class probability distribution",
            )
            probability_chart.update_xaxes(tickformat=".0%", range=[0, 1])
            probability_chart.update_traces(
                hovertemplate="%{y}<br><b>%{x:.2%}</b><extra></extra>",
                texttemplate="%{x:.1%}", textposition="outside", cliponaxis=False,
            )
            st.plotly_chart(plot_layout(probability_chart, height=300), width="stretch", config=PLOT_CONFIG)
        except InferenceUnavailable as exc:
            st.warning(str(exc))
    else:
        empty_state(
            "No inspection result yet",
            "Upload a casting image and run an integrated trained model. Predictions are never simulated.",
            "inspection",
        )

    with st.expander("Image evidence and preprocessing"):
        original_col, processed_col = st.columns(2, gap="large")
        with original_col:
            st.markdown("#### Original image")
            if image is None:
                empty_state("Awaiting image", "Upload a casting image to begin.", "upload")
            else:
                st.image(image, width="stretch")
                st.caption(f"Source · {image.width} × {image.height} px · {image.mode}")

        with processed_col:
            st.markdown("#### Model-ready preview")
            if image is None:
                empty_state("Preprocessing preview", "The notebook-matched representation will appear here.", "scan")
            else:
                preview = prepare_preview(image, spec.input_size, spec.color_mode, spec.resize_mode)
                st.image(preview, width="stretch")
                st.caption(
                    f"{spec.color_mode.title()} · {spec.input_size[0]} × {spec.input_size[1]} px · "
                    f"{spec.resize_mode} resize · {spec.preprocessing.replace('_', ' ')}"
                )


def render_model_analytics() -> None:
    page_header(
        "Model Analytics",
        "Compare measured classification quality, confusion behavior and computational cost across all architectures.",
        "Experimental evidence",
        compact=True,
        variant="analytics",
    )
    metrics = load_model_metrics()
    matrices = load_confusion_matrices()
    if metrics.ready:
        st.markdown('<div class="fv-provenance">Measured notebook export · 4 evaluated architectures</div>', unsafe_allow_html=True)
    else:
        artifact_status(False, metrics.error or "Metrics unavailable")

    section_title(
        "Comparative performance",
        "Accuracy, precision, recall and F1-score are rendered directly from the exported evaluation artifact.",
    )
    if not metrics.ready:
        empty_state(
            "Awaiting measured metrics",
            "Export artifacts/model_metrics.csv after evaluation. The chart surface is ready and will not invent placeholder results.",
            "chart",
        )
    else:
        frame = metrics.data
        metric_columns = [name for name in ("accuracy", "precision", "recall", "f1_score") if name in frame.columns]
        long = frame.melt(id_vars="model", value_vars=metric_columns, var_name="metric", value_name="score").dropna()
        long["metric"] = long["metric"].map(
            {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1_score": "F1-score"}
        )
        fig = px.scatter(
            long,
            x="score",
            y="model",
            color="metric",
            color_discrete_sequence=["#c87932", "#d9a269", "#8f9997", "#5f6a69"],
            title="Measured classification metrics",
            labels={"model": "Architecture", "score": "Score", "metric": "Metric"},
        )
        fig.update_traces(
            marker=dict(size=12, line=dict(width=1, color="#111516")),
            hovertemplate="%{y}<br>%{fullData.name}: <b>%{x:.2%}</b><extra></extra>",
        )
        if not long.empty and long["score"].max() <= 1.001:
            fig.update_xaxes(tickformat=".0%", range=[0, 1.025], tickvals=[0, .2, .4, .6, .8, 1])
        else:
            fig.update_xaxes(ticksuffix="%", range=[0, 100])
        fig.update_yaxes(title=None)
        fig.update_layout(legend_title_text=None)
        st.plotly_chart(plot_layout(fig, height=360), width="stretch", config=PLOT_CONFIG)

    section_title(
        "Confusion behavior",
        "Inspect true and predicted class counts for one exported architecture at a time.",
    )
    if not matrices.ready:
        empty_state(
            "Awaiting confusion matrices",
            "Export artifacts/confusion_matrices.json with labels and measured matrix values for each model.",
            "scan",
        )
    else:
        matrix_name = st.selectbox("Confusion matrix architecture", tuple(matrices.data))
        entry = matrices.data[matrix_name]
        matrix = np.asarray(entry["matrix"])
        heatmap = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=entry["labels"],
                y=entry["labels"],
                text=matrix,
                texttemplate="%{text}",
                colorscale=[[0, "#111516"], [0.45, "#67401f"], [1, "#d58a45"]],
                colorbar=dict(title="Images"),
                hovertemplate="Actual %{y}<br>Predicted %{x}<br>Count %{z}<extra></extra>",
            )
        )
        heatmap.update_layout(title=f"{matrix_name} confusion matrix")
        heatmap.update_xaxes(title="Predicted class")
        heatmap.update_yaxes(title="Actual class", autorange="reversed")
        st.plotly_chart(plot_layout(heatmap), width="stretch", config=PLOT_CONFIG)

    section_title(
        "Risk and complexity",
        "Keep missed defects visible beside parameter count and measured inference latency.",
    )
    if not metrics.ready:
        empty_state(
            "Awaiting complexity export",
            "Optional columns parameters, inference_ms and false_negatives will activate the risk and complexity views.",
            "chip",
        )
    else:
        available = [column for column in ("false_negatives", "parameters", "inference_ms") if column in metrics.data.columns]
        if not available:
            empty_state(
                "Complexity fields not supplied",
                "Add parameters, inference_ms or false_negatives to model_metrics.csv when those measured values are ready.",
                "chip",
            )
        else:
            selected_measure = st.selectbox(
                "Analysis measure",
                available,
                format_func=lambda value: value.replace("_", " ").title(),
            )
            risk = metrics.data[["model", selected_measure]].dropna()
            fig = px.bar(
                risk,
                x=selected_measure,
                y="model",
                orientation="h",
                color_discrete_sequence=["#c87932"],
                title=selected_measure.replace("_", " ").title(),
                labels={"model": "Architecture", selected_measure: selected_measure.replace("_", " ").title()},
            )
            st.plotly_chart(plot_layout(fig, height=340), width="stretch", config=PLOT_CONFIG)

def render_methodology() -> None:
    page_header(
        "Methodology",
        "A leakage-aware workflow from dataset partitioning through controlled fine-tuning and model selection.",
        "Training pipeline",
        compact=True,
        variant="methodology",
    )
    stages = [
        ("Partition", "Leakage prevention", "Separate train, validation and test data before any learned or augmented transformations are applied."),
        ("Prepare", "Image pipeline", "Decode, resize and normalize casting images; apply augmentation to the training stream only."),
        ("Learn", "CNN training", "Train baseline and improved convolutional models with batch normalization, regularization and early stopping."),
        ("Transfer", "Feature extraction", "Initialize MobileNetV2 and EfficientNetB0 from pretrained weights and begin with frozen feature backbones."),
        ("Refine", "Fine-tuning", "Unfreeze selected backbone layers, reduce the learning rate and monitor validation behavior carefully."),
        ("Select", "Comparative evaluation", "Compare held-out metrics, confusion behavior, missed defects and complexity before selecting a model."),
    ]
    flow = "".join(
        f"<div class='fv-flow-step'><strong>{escape(short)}</strong><span>{escape(title)}</span></div>"
        for short, title, _ in stages
    )
    st.markdown(f'<div class="fv-flow">{flow}</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="fv-method-grid fv-scroll-reveal">
            <div><strong>Leakage control</strong><span>Partition before augmentation, restrict learned transformations to training data, and reserve the test set for final evaluation.</span></div>
            <div><strong>Transfer-learning protocol</strong><span>Freeze feature backbones first, then unfreeze selected layers at a lower learning rate with early stopping.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="fv-method-note"><strong>Selection discipline</strong><span>Held-out metrics, false negatives, confusion behavior and model cost are reviewed together before deployment.</span></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    requested_page = st.query_params.get("page")
    initial_page = requested_page if requested_page in PAGES else "Live Inspection"
    st.session_state.setdefault("page", initial_page)
    sidebar_brand()
    st.sidebar.radio("Application navigation", PAGES, key="page")
    sidebar_footer()

    renderers = {
        "Overview": render_overview,
        "Live Inspection": render_live_inspection,
        "Model Analytics": render_model_analytics,
        "Methodology": render_methodology,
    }
    renderers[st.session_state.page]()


if __name__ == "__main__":
    main()
