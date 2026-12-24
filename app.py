"""FoundryVision AI — industrial casting inspection research application."""

from __future__ import annotations

from html import escape
from pathlib import Path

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
    icon,
    inject_styles,
    page_header,
    section_title,
    sidebar_brand,
    sidebar_footer,
)
from services.artifacts import (
    BENCHMARK_METRICS,
    load_confusion_matrices,
    load_model_metrics,
    load_research_benchmarks,
)
from services.inference import InferenceUnavailable, load_registry, predict, prepare_preview


ROOT = Path(__file__).resolve().parent
PAGES = ("Overview", "Live Inspection", "Model Analytics", "Research Benchmarks", "Methodology")
PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


st.set_page_config(
    page_title="FoundryVision AI",
    page_icon="assets/hero-background.png",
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
        margin=dict(l=22, r=18, t=58, b=32),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,18,19,.82)",
        font=dict(family="Segoe UI, Arial", color="#c7c9c6", size=13),
        title_font=dict(color="#efede7", size=18),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="#15191b", bordercolor="#4b4f4e", font_color="#f1efe9"),
    )
    fig.update_xaxes(gridcolor="rgba(224,220,210,.07)", linecolor="rgba(224,220,210,.14)")
    fig.update_yaxes(gridcolor="rgba(224,220,210,.07)", linecolor="rgba(224,220,210,.14)")
    return fig


def render_overview() -> None:
    hero()
    cta, note = st.columns([1, 3], vertical_alignment="center")
    with cta:
        st.button(
            "Start live inspection",
            type="primary",
            width="stretch",
            on_click=switch_page,
            args=("Live Inspection",),
        )
    with note:
        st.caption("Verified EfficientNetB0 inference and measured evaluation evidence are integrated for offline use.")

    st.markdown(
        """
        <div class="fv-spec-row">
            <div class="fv-spec"><strong>Four architectures</strong><span>Basic CNN, Improved CNN, MobileNetV2 and EfficientNetB0</span></div>
            <div class="fv-spec"><strong>Artifact-driven evidence</strong><span>Measured results are loaded from the completed notebook exports</span></div>
            <div class="fv-spec"><strong>Local operation</strong><span>Images, styling and model execution remain available offline</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_title(
        "An inspection workspace, not a demo dashboard.",
        "The interface keeps the casting image, model state and decision evidence in one deliberate workflow.",
    )
    preview, copy = st.columns([1.65, 1], gap="large", vertical_alignment="center")
    with preview:
        st.image(ROOT / "assets" / "ui-reference.png", width="stretch")
    with copy:
        st.markdown(
            """
            ### Built around the operator’s question

            Upload one casting image, verify the exact preprocessing input, choose an integrated architecture and inspect the resulting class, confidence and inference time.

            The same evidence chain continues into comparative evaluation, missed-defect analysis and literature benchmarking—without presenting placeholder numbers as experimental findings.
            """
        )
        st.button(
            "Open model analytics",
            width="stretch",
            on_click=switch_page,
            args=("Model Analytics",),
        )

    section_title(
        "Architecture track",
        "A compact research surface for baseline learning, regularized CNN development and transfer-learning comparisons.",
    )
    architecture_rows = [
        ("Basic CNN", "Baseline", "Establishes a transparent convolutional reference point."),
        ("Improved CNN", "Regularized", "Extends the baseline with augmentation, normalization and regularization."),
        ("MobileNetV2", "Transfer learning", "Tests a lightweight pretrained feature extractor and staged fine-tuning."),
        ("EfficientNetB0", "Transfer learning", "Evaluates compound-scaled pretrained features and fine-tuning."),
    ]
    rows = "".join(
        f"<div class='fv-stage'><div class='fv-stage-index'>{escape(track)}</div><div><h3>{escape(name)}</h3><p>{escape(detail)}</p></div></div>"
        for name, track, detail in architecture_rows
    )
    st.markdown(rows, unsafe_allow_html=True)


def render_live_inspection() -> None:
    page_header(
        "Live Inspection",
        "Upload a casting image, review its model-ready representation and run an integrated architecture when the trained artifact is available.",
        "Inspection workspace",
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

    st.markdown("<div style='height:.55rem'></div>", unsafe_allow_html=True)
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

    original_col, processed_col = st.columns(2, gap="large")
    with original_col:
        st.markdown("#### Original image")
        if image is None:
            empty_state("Awaiting casting image", "Upload an image to begin the inspection sequence.", "upload")
        else:
            st.image(image, width="stretch")
            st.caption(f"Source · {image.width} × {image.height} px · {image.mode}")

    with processed_col:
        st.markdown("#### Model-ready preview")
        if image is None:
            empty_state(
                "Preprocessing preview",
                "The notebook-matched grayscale conversion and 128 × 128 stretch resize will appear here.",
                "scan",
            )
        else:
            preview = prepare_preview(image, spec.input_size, spec.color_mode, spec.resize_mode)
            st.image(preview, width="stretch")
            st.caption(
                f"{spec.color_mode.title()} · {spec.input_size[0]} × {spec.input_size[1]} px · "
                f"{spec.resize_mode} resize · normalization: {spec.preprocessing.replace('_', ' ')}"
            )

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
            st.caption("Connect this architecture in `models/model_manifest.json` to enable inference.")
        elif not spec.artifact_ready:
            st.caption("Manifest connected; awaiting the configured model or weights artifact.")
        else:
            st.caption(
                f"Ready to run {selected_name} locally at threshold {spec.threshold:.2f}. "
                "No image data leaves this application."
            )

    section_title(
        "Inspection output",
        "Classification evidence is shown only after a real model completes inference.",
    )
    if inspect and image is not None:
        try:
            with st.spinner(f"Running {selected_name} inspection…"):
                result = predict(image, spec)
            st.markdown(
                f"""
                <div class="fv-result">
                    <div class="fv-result-label">Predicted class</div>
                    <div class="fv-result-value">{escape(result.label)}</div>
                    <div class="fv-result-meta">Confidence {result.confidence:.2%} &nbsp;·&nbsp; {escape(selected_name)} &nbsp;·&nbsp; {result.inference_ms:.1f} ms</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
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
            st.plotly_chart(plot_layout(probability_chart, height=300), width="stretch", config=PLOT_CONFIG)
        except InferenceUnavailable as exc:
            st.warning(str(exc))
    else:
        empty_state(
            "No inspection result yet",
            "Upload a casting image and run an integrated trained model. Predictions are never simulated.",
            "chip",
        )


def render_model_analytics() -> None:
    page_header(
        "Model Analytics",
        "Compare measured classification quality, missed defects, confusion behavior and computational complexity across the four architectures.",
        "Experimental evidence",
    )
    metrics = load_model_metrics()
    matrices = load_confusion_matrices()
    artifact_status(metrics.ready, "Measured model metrics loaded" if metrics.ready else metrics.error or "Metrics unavailable")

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
        fig = px.bar(
            long,
            x="model",
            y="score",
            color="metric",
            barmode="group",
            color_discrete_sequence=["#c87932", "#d9a269", "#8f9997", "#5f6a69"],
            title="Measured classification metrics",
            labels={"model": "Architecture", "score": "Score", "metric": "Metric"},
        )
        if not long.empty and long["score"].max() <= 1.001:
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(plot_layout(fig), width="stretch", config=PLOT_CONFIG)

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

    section_title(
        "Exported experiment evidence",
        "Rendered figures are preserved from the completed notebook alongside the interactive normalized artifacts.",
    )
    visualizations = {
        "Dataset sample": "visualization_01.png",
        "Basic CNN accuracy history": "visualization_02.png",
        "Basic CNN loss history": "visualization_03.png",
        "Exported confusion matrices": "visualization_04.png",
        "Exported performance dashboard": "visualization_05.png",
        "Notebook inference example": "visualization_07.png",
    }
    available_visualizations = {
        label: ROOT / "artifacts" / "visualizations" / filename
        for label, filename in visualizations.items()
        if (ROOT / "artifacts" / "visualizations" / filename).exists()
    }
    if available_visualizations:
        selected_visualization = st.selectbox("Notebook visualization", tuple(available_visualizations))
        st.image(available_visualizations[selected_visualization], width="stretch")
        st.caption("Direct export from the completed Colab notebook; values are not regenerated or substituted.")
    else:
        empty_state("Awaiting notebook figures", "No exported visualization files are available.", "image")


def render_research_benchmarks() -> None:
    page_header(
        "Research Benchmarks",
        "Place verified literature findings beside measured project results while preserving dataset, source and evaluation context.",
        "Evidence comparison",
    )
    benchmarks = load_research_benchmarks()
    artifact_status(
        benchmarks.ready,
        "Verified benchmark dataset loaded" if benchmarks.ready else benchmarks.error or "Benchmarks unavailable",
    )

    section_title(
        "Literature and experiment comparison",
        "Rows remain source-labeled so differences in datasets and evaluation protocols are visible rather than flattened into an artificial ranking.",
    )
    if not benchmarks.ready:
        empty_state(
            "Awaiting verified benchmark sources",
            "Add artifacts/research_benchmarks.csv after literature values and this project's experimental results have been checked.",
            "flask",
        )
        st.markdown(
            """
            <div class="fv-spec-row">
                <div class="fv-spec"><strong>Source traceability</strong><span>Paper title or project experiment identifier</span></div>
                <div class="fv-spec"><strong>Evaluation context</strong><span>Year, architecture and dataset retained per row</span></div>
                <div class="fv-spec"><strong>Comparable metrics</strong><span>Only supplied, verified measures are visualized</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        exported_comparison = ROOT / "artifacts" / "visualizations" / "visualization_06.png"
        if exported_comparison.exists():
            st.image(exported_comparison, width="stretch")
            st.caption(
                "Notebook-exported proposal comparison. Source-level literature records were not included in the artifact bundle, "
                "so the interactive verified benchmark table remains intentionally disabled."
            )
        return

    frame = benchmarks.data
    metric_options = [metric for metric in BENCHMARK_METRICS if metric in frame.columns and frame[metric].notna().any()]
    selected_metric = st.selectbox("Comparison metric", metric_options, format_func=lambda value: value.replace("_", " ").title())
    plot_frame = frame.dropna(subset=[selected_metric]).copy()
    plot_frame["label"] = plot_frame["source"].astype(str) + " · " + plot_frame["model"].astype(str)
    fig = px.bar(
        plot_frame,
        x=selected_metric,
        y="label",
        orientation="h",
        color="result_type",
        color_discrete_map={"literature": "#7c8583", "experiment": "#c87932"},
        title=f"Verified {selected_metric.replace('_', ' ')} comparison",
        labels={"label": "Source and architecture", selected_metric: selected_metric.replace("_", " ").title()},
        hover_data=["dataset", "year"],
    )
    if plot_frame[selected_metric].max() <= 1.001:
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(plot_layout(fig, height=max(390, 80 + len(plot_frame) * 38)), width="stretch", config=PLOT_CONFIG)

    display_columns = [column for column in ("source", "year", "model", "dataset", "result_type", *BENCHMARK_METRICS, "url") if column in frame.columns]
    st.dataframe(frame[display_columns], width="stretch", hide_index=True)
    st.caption("Benchmark values are descriptive comparisons; cross-dataset results should not be treated as a controlled leaderboard.")


def render_methodology() -> None:
    page_header(
        "Methodology",
        "A leakage-aware deep-learning workflow from dataset partitioning through controlled fine-tuning and evidence-based model selection.",
        "Research workflow",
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
        for short, title, _ in stages[:-1]
    )
    st.markdown(f'<div class="fv-flow">{flow}</div>', unsafe_allow_html=True)

    section_title(
        "Controlled experimental sequence",
        "Each stage exists to protect validity, improve generalization or make the final comparison more decision-useful.",
    )
    detailed = "".join(
        f"<div class='fv-stage'><div class='fv-stage-index'>{index:02d}</div><div><h3>{escape(title)}</h3><p>{escape(detail)}</p></div></div>"
        for index, (_, title, detail) in enumerate(stages, start=1)
    )
    st.markdown(detailed, unsafe_allow_html=True)

    section_title(
        "Selection principles",
        "The strongest candidate is the model that balances defect sensitivity, stable generalization and practical inference cost—not simply the highest isolated score.",
    )
    left, middle, right = st.columns(3, gap="large")
    principles = [
        (left, "Leakage discipline", "Fit and tune on training and validation partitions; reserve the test split for final evaluation."),
        (middle, "Missed-defect visibility", "Examine recall, false negatives and confusion matrices alongside aggregate metrics."),
        (right, "Deployment realism", "Review parameter count and measured latency with classification quality before integration."),
    ]
    for column, title, detail in principles:
        with column:
            st.markdown(
                f'<div class="fv-panel"><div class="fv-panel-label">{escape(title)}</div><p style="color:#969a98;margin:0">{escape(detail)}</p></div>',
                unsafe_allow_html=True,
            )


def main() -> None:
    st.session_state.setdefault("page", "Overview")
    sidebar_brand()
    st.sidebar.radio("Application navigation", PAGES, key="page")
    sidebar_footer()

    renderers = {
        "Overview": render_overview,
        "Live Inspection": render_live_inspection,
        "Model Analytics": render_model_analytics,
        "Research Benchmarks": render_research_benchmarks,
        "Methodology": render_methodology,
    }
    renderers[st.session_state.page]()


if __name__ == "__main__":
    main()
