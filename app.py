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
    footer,
    hero,
    icon,
    inject_styles,
    media_carousel,
    page_header,
    section_title,
    topbar_brand,
)
from services.artifacts import (
    load_confusion_matrices,
    load_model_metrics,
)
from services.inference import InferenceUnavailable, load_registry, predict, prepare_preview


PAGES = ("Overview", "Live Inspection", "Model Analytics", "Methodology")
PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


st.set_page_config(
    page_title="FoundryVision AI",
    page_icon="assets/favicon.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_styles()


def switch_page(page: str) -> None:
    st.session_state.page = page


def sync_page(widget_key: str) -> None:
    """Keep the desktop and mobile navigation controls on one page state."""
    st.session_state.page = st.session_state[widget_key]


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
    st.button(
        "Start live inspection",
        type="primary",
        width="content",
        on_click=switch_page,
        args=("Live Inspection",),
    )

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
    section_title(
        "From image to inspection decision",
        "A focused workflow keeps every prediction traceable from the uploaded casting image to the final classification output.",
    )
    st.markdown(
        f"""
        <div class="fv-overview-workflow fv-scroll-reveal">
            <div><i>{icon('image', 18)}</i><strong>Capture</strong><span>Upload a clear casting image and retain the original preview for direct visual comparison.</span></div>
            <div><i>{icon('scan', 18)}</i><strong>Standardize</strong><span>Apply the notebook-verified grayscale resize and normalization contract before inference.</span></div>
            <div><i>{icon('chip', 18)}</i><strong>Classify</strong><span>Run the selected local architecture and review its class, confidence and measured inference time.</span></div>
        </div>
        <div class="fv-overview-note"><strong>Designed for evidence-led review.</strong><span>Model analytics and confusion behavior remain connected to the exported experimental artifacts.</span></div>
        """,
        unsafe_allow_html=True,
    )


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

    inspect = st.button(
        "Inspect casting",
        type="primary",
        width="content",
        disabled=image is None,
    )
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
    workflow = (
        ("shield", "Clean", "Hash audit"),
        ("image", "Prepare", "128 × 128"),
        ("layers", "Learn", "Two CNNs"),
        ("chip", "Transfer", "Two backbones"),
        ("scan", "Refine", "Last 30 layers"),
        ("chart", "Evaluate", "Held-out test"),
        ("aperture", "Validate", "Five folds"),
    )
    workflow_html = "".join(
        f"<div class='fv-method-node'><i>{icon(icon_name, 20)}</i><strong>{label}</strong><span>{detail}</span></div>"
        for icon_name, label, detail in workflow
    )
    st.markdown(f'<div class="fv-method-pipeline fv-scroll-reveal">{workflow_html}</div>', unsafe_allow_html=True)

    st.markdown(
        f"""
        <section class="fv-method-section fv-scroll-reveal">
            <div class="fv-method-section-head"><i>{icon('shield', 24)}</i><div><small>Dataset integrity</small><h2>Clean before learning</h2></div></div>
            <div class="fv-method-foundation">
                <div class="fv-data-map">
                    <div><span>Original train</span><strong>6,633</strong></div>
                    <b>SHA-256 audit</b>
                    <div class="accent"><span>Clean development set</span><strong>6,569</strong></div>
                    <b>Test isolation</b>
                    <div><span>Original test set</span><strong>715</strong></div>
                </div>
                <div class="fv-method-brief">
                    <strong>Leakage barrier</strong>
                    <p>Exact train–test overlaps and repeated training images are removed by file hash. Conflicting-label duplicates are excluded rather than reassigned.</p>
                    <span>def_front · class 0</span><span>ok_front · class 1</span>
                </div>
            </div>
        </section>

        <section class="fv-method-section fv-scroll-reveal">
            <div class="fv-method-section-head"><i>{icon('image', 24)}</i><div><small>Input pipeline</small><h2>One controlled image contract</h2></div></div>
            <div class="fv-preprocess-flow">
                <div><strong>Decode</strong><span>Grayscale channel</span></div><em></em>
                <div><strong>Resize</strong><span>128 × 128 pixels</span></div><em></em>
                <div><strong>Normalize</strong><span>Pixel range [0, 1]</span></div><em></em>
                <div><strong>Augment</strong><span>Train stream only</span></div>
            </div>
            <div class="fv-method-callout"><strong>80 / 20</strong><span>The cleaned development set uses a reproducible training–validation split with seed 42. The original test folder stays outside optimization.</span></div>
        </section>

        <section class="fv-method-section fv-scroll-reveal">
            <div class="fv-method-section-head"><i>{icon('chip', 24)}</i><div><small>Architecture study</small><h2>Four models, one comparison protocol</h2></div></div>
            <div class="fv-architecture-grid">
                <article><div class="fv-architecture-icon">{icon('layers', 22)}</div><small>Baseline</small><h3>Basic CNN</h3><p>32-filter convolution, max pooling, 20% dropout, dense head and sigmoid output.</p></article>
                <article><div class="fv-architecture-icon">{icon('layers', 22)}</div><small>Regularized</small><h3>Improved CNN</h3><p>32→64→128 feature blocks, batch normalization, augmentation, global pooling and 30% dropout.</p></article>
                <article><div class="fv-architecture-icon">{icon('chip', 22)}</div><small>Transfer</small><h3>MobileNetV2</h3><p>Grayscale→RGB, [-1, 1] scaling, frozen ImageNet backbone and a 64-unit classification head.</p></article>
                <article><div class="fv-architecture-icon">{icon('chip', 22)}</div><small>Selected</small><h3>EfficientNetB0</h3><p>Grayscale→RGB, restored 0–255 range, global pooling and the same controlled binary head.</p></article>
            </div>
        </section>

        <section class="fv-method-section fv-scroll-reveal">
            <div class="fv-method-section-head"><i>{icon('scan', 24)}</i><div><small>Training control</small><h2>Freeze, adapt, verify</h2></div></div>
            <div class="fv-training-track">
                <div><span>01</span><strong>Feature extraction</strong><p>Train each new classifier while the pretrained backbone remains frozen.</p></div>
                <div><span>02</span><strong>Fine-tuning</strong><p>Unfreeze the final 30 layers, keep batch normalization frozen and lower Adam to 1×10⁻⁵.</p></div>
                <div><span>03</span><strong>Guard rails</strong><p>Early stopping restores best weights; plateau detection halves learning rate to 1×10⁻⁶.</p></div>
                <div><span>04</span><strong>Rollback</strong><p>EfficientNetB0 restores frozen-stage weights whenever fine-tuning worsens validation loss.</p></div>
            </div>
        </section>

        <section class="fv-method-section fv-scroll-reveal">
            <div class="fv-method-section-head"><i>{icon('chart', 24)}</i><div><small>Evaluation</small><h2>Defect risk drives selection</h2></div></div>
            <div class="fv-evaluation-flow">
                <div><strong>Same test set</strong><span>All four architectures</span></div>
                <div><strong>Threshold 0.50</strong><span>Sigmoid decision rule</span></div>
                <div><strong>Defective is positive</strong><span>Precision · recall · F1</span></div>
                <div><strong>Error inspection</strong><span>Confusion matrices · missed defects</span></div>
            </div>
        </section>

        <section class="fv-cv-section fv-scroll-reveal">
            <div class="fv-cv-copy">
                <small>Stability study</small><h2>Stratified 5-fold cross-validation</h2>
                <p>EfficientNetB0 is rebuilt for every fold on the cleaned development set. Each fold repeats frozen-head training and controlled fine-tuning; the original test set remains separate.</p>
                <div class="fv-cv-summary"><strong>99.62%</strong><span>mean accuracy</span><b>± 0.15%</b><span>standard deviation</span></div>
            </div>
            <div class="fv-fold-chart" aria-label="Five fold accuracies from the completed notebook">
                <div><span>Fold 1</span><i><b style="width:39.12%"></b></i><strong>99.39%</strong></div>
                <div><span>Fold 2</span><i><b style="width:77.17%"></b></i><strong>99.77%</strong></div>
                <div><span>Fold 3</span><i><b style="width:69.56%"></b></i><strong>99.70%</strong></div>
                <div><span>Fold 4</span><i><b style="width:54.34%"></b></i><strong>99.54%</strong></div>
                <div><span>Fold 5</span><i><b style="width:69.54%"></b></i><strong>99.70%</strong></div>
                <small>Scale: 99.0–100.0% · completed notebook results</small>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    requested_page = st.query_params.get("page")
    initial_page = requested_page if requested_page in PAGES else "Overview"
    st.session_state.setdefault("page", initial_page)
    st.session_state["desktop_page"] = st.session_state.page
    st.session_state["mobile_page"] = st.session_state.page

    with st.sidebar:
        topbar_brand()
        st.radio(
            "Application navigation",
            PAGES,
            key="mobile_page",
            on_change=sync_page,
            args=("mobile_page",),
        )

    brand, navigation = st.columns([1, 2.35], vertical_alignment="center")
    with brand:
        topbar_brand()
    with navigation:
        st.segmented_control(
            "Application navigation",
            PAGES,
            key="desktop_page",
            selection_mode="single",
            label_visibility="collapsed",
            width="stretch",
            on_change=sync_page,
            args=("desktop_page",),
        )

    renderers = {
        "Overview": render_overview,
        "Live Inspection": render_live_inspection,
        "Model Analytics": render_model_analytics,
        "Methodology": render_methodology,
    }
    renderers[st.session_state.page]()
    footer()


if __name__ == "__main__":
    main()
