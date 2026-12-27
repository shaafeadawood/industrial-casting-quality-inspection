"""Visual system and small UI primitives for the Streamlit application."""

from __future__ import annotations

import base64
from functools import lru_cache
from html import escape
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
MEDIA = ROOT / "static" / "media"


@lru_cache(maxsize=12)
def image_data_uri(filename: str) -> str:
    """Return a local image as a data URI so the interface remains offline-safe."""
    path = ASSETS / filename
    if not path.exists():
        return ""
    mime_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".svg": "image/svg+xml",
    }
    mime = mime_types.get(path.suffix.lower(), "application/octet-stream")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


@lru_cache(maxsize=20)
def media_data_uri(filename: str) -> str:
    """Embed trusted repository media without relying on a deployment URL prefix."""
    path = MEDIA / filename
    if not path.is_file() or path.parent != MEDIA:
        return ""
    mime_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
    }
    mime = mime_types.get(path.suffix.lower())
    if mime is None:
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def icon(name: str, size: int = 20) -> str:
    """Minimal inline SVG icon set; no network icon dependency is required."""
    paths = {
        "aperture": '<circle cx="12" cy="12" r="9"/><path d="M14.3 3.3 10 10.5M20.6 8.2l-8.5.1M18.3 17.2 14 10M9.7 20.7l4.3-7.2M3.4 15.8l8.5-.1M5.7 6.8 10 14"/>',
        "upload": '<path d="M12 16V4m0 0L7 9m5-5 5 5"/><path d="M5 15v4h14v-4"/>',
        "scan": '<path d="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4"/><circle cx="12" cy="12" r="3"/>',
        "chart": '<path d="M4 20V10m6 10V4m6 16v-7m4 7H2"/>',
        "layers": '<path d="m12 3 9 5-9 5-9-5 9-5Z"/><path d="m3 12 9 5 9-5M3 16l9 5 9-5"/>',
        "flask": '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3"/><path d="M8 15h8"/>',
        "chip": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 1v5m6-5v5M9 18v5m6-5v5M1 9h5m-5 6h5m12-6h5m-5 6h5"/>',
        "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/><path d="m4 18 5-5 4 4 3-3 4 4"/>',
        "check": '<path d="m5 12 4 4L19 6"/>',
        "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
        "shield": '<path d="M12 3 4 6v5c0 5 3.4 8.4 8 10 4.6-1.6 8-5 8-10V6l-8-3Z"/><path d="m8.5 12 2.2 2.2 4.8-5"/>',
    }
    body = paths.get(name, paths["aperture"])
    return (
        f'<svg viewBox="0 0 24 24" width="{size}" height="{size}" '
        'fill="none" stroke="currentColor" stroke-width="1.7" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{body}</svg>'
    )


def inject_styles() -> None:
    """Apply the complete FoundryVision visual system."""
    texture = image_data_uri("metal-texture.webp")
    inspection = image_data_uri("inspection-illustration.svg")
    st.markdown(
        f"""
        <style>
        :root {{
            --fv-bg: #080a0b;
            --fv-panel: #101315;
            --fv-panel-2: #15191b;
            --fv-line: rgba(228, 224, 214, .14);
            --fv-line-strong: rgba(228, 224, 214, .28);
            --fv-text: #f1efe9;
            --fv-muted: #9fa2a1;
            --fv-bronze: #c87932;
            --fv-bronze-soft: #e2a363;
            --fv-green: #78a58e;
            --fv-red: #c36d63;
            --fv-radius: 6px;
        }}

        html, body, [class*="css"] {{
            font-family: "Segoe UI Variable", "Segoe UI", Arial, sans-serif;
        }}

        .stApp {{
            color: var(--fv-text);
            background-image: radial-gradient(circle at 78% 3%, rgba(117, 75, 40, .12), transparent 34rem), url('{texture}');
            background-color: var(--fv-bg);
            background-blend-mode: normal, soft-light;
            background-size: auto, 768px;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
            height: 2.25rem;
        }}

        [data-testid="stMainBlockContainer"] {{
            max-width: 1580px;
            padding: .7rem clamp(1.25rem, 2.6vw, 3rem) 3.5rem;
            animation: fv-page-in .32s cubic-bezier(.2,.7,.2,1) both;
        }}

        [data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {{ display:none !important; }}
        [data-testid="stMain"] {{ width:100%; }}

        [data-testid="stHorizontalBlock"]:has(.fv-top-brand) {{
            position:sticky;
            top:.55rem;
            z-index:50;
            display:grid !important;
            grid-template-columns:minmax(245px,.8fr) minmax(680px,2.35fr);
            align-items:center;
            gap:1.25rem;
            min-height:4.5rem;
            margin:0 0 1.1rem;
            padding:.65rem .8rem;
            border:1px solid var(--fv-line);
            border-radius:8px;
            background:linear-gradient(105deg, rgba(16,19,20,.97), rgba(9,11,12,.95));
            box-shadow:0 18px 45px rgba(0,0,0,.28), inset 0 1px rgba(255,255,255,.04);
            backdrop-filter:blur(16px);
        }}
        [data-testid="stHorizontalBlock"]:has(.fv-top-brand) > [data-testid="stColumn"] {{ width:auto !important; flex:initial !important; min-width:0; }}
        .fv-top-brand {{ display:flex; align-items:center; gap:.72rem; min-height:2.7rem; }}
        .fv-top-brand img {{ width:38px; height:38px; flex:0 0 auto; filter:drop-shadow(0 5px 10px rgba(0,0,0,.5)); }}
        .fv-top-brand strong {{ display:block; color:var(--fv-text); font-size:1.06rem; font-weight:680; letter-spacing:-.03em; white-space:nowrap; }}
        .fv-top-brand strong span {{ color:var(--fv-bronze-soft); }}
        .fv-top-brand small {{ display:block; margin-top:.14rem; color:#767b79; font-size:.66rem; letter-spacing:.14em; text-transform:uppercase; }}
        [data-testid="stHorizontalBlock"]:has(.fv-top-brand) [data-testid="stWidgetLabel"] {{ display:none; }}
        [data-testid="stHorizontalBlock"]:has(.fv-top-brand) [role="radiogroup"],
        [data-testid="stHorizontalBlock"]:has(.fv-top-brand) [data-baseweb="button-group"] {{ display:grid !important; grid-template-columns:repeat(4,minmax(0,1fr)); width:100%; gap:.32rem; }}
        [data-testid="stHorizontalBlock"]:has(.fv-top-brand) button {{
            min-height:2.65rem;
            padding:.5rem .9rem;
            border-radius:4px !important;
            border:1px solid transparent !important;
            background:transparent !important;
            color:#aeb2af !important;
            font-weight:580 !important;
            box-shadow:none !important;
            transition:color .18s ease, background .18s ease, border-color .18s ease !important;
        }}
        [data-testid="stHorizontalBlock"]:has(.fv-top-brand) button:hover {{ color:#fff !important; background:rgba(255,255,255,.045) !important; }}
        [data-testid="stHorizontalBlock"]:has(.fv-top-brand) button[aria-checked="true"] {{ color:#fff !important; border-color:rgba(200,121,50,.42) !important; background:linear-gradient(180deg, rgba(171,94,34,.34), rgba(109,62,28,.18)) !important; }}

        h1, h2, h3 {{
            color: var(--fv-text) !important;
            letter-spacing: -.035em !important;
            font-weight: 520 !important;
        }}

        p {{ line-height: 1.68; }}

        .fv-eyebrow {{
            display: flex;
            align-items: center;
            gap: .7rem;
            color: var(--fv-bronze-soft);
            font-size: .8rem;
            font-weight: 650;
            letter-spacing: .17em;
            text-transform: uppercase;
            margin-bottom: 1rem;
        }}
        .fv-eyebrow:after {{
            content: "";
            width: 3.5rem;
            height: 1px;
            background: linear-gradient(90deg, var(--fv-bronze), transparent);
        }}

        .fv-hero {{
            min-height: 560px;
            height: clamp(560px, 66vh, 760px);
            position: relative;
            overflow: hidden;
            border: 0;
            border-radius: 8px;
            background-position: center;
            background-size: cover;
            display: flex;
            align-items: center;
            box-shadow: 0 28px 70px rgba(0,0,0,.34);
            isolation: isolate;
        }}
        .fv-hero:before {{
            content: "";
            position: absolute;
            inset: 0;
            z-index: -1;
            background: linear-gradient(90deg, rgba(5,7,8,.98) 0%, rgba(5,7,8,.84) 38%, rgba(5,7,8,.20) 70%, rgba(5,7,8,.26) 100%);
        }}
        .fv-hero-media {{
            position: absolute;
            inset: 0;
            z-index: -2;
            width: 100%;
            height: 100%;
            object-fit: cover;
            object-position: center 52%;
            filter: saturate(.96) contrast(1.07) brightness(.78);
            transition:transform 1.1s cubic-bezier(.2,.7,.2,1), filter .6s ease;
        }}
        .fv-hero video.fv-hero-media {{ width:100% !important; height:100% !important; object-fit:cover !important; }}
        .fv-hero:hover .fv-hero-media {{ transform:scale(1.025); filter:saturate(1.04) contrast(1.08) brightness(.82); }}
        .fv-hero:after {{
            content: "";
            position: absolute;
            inset: 0;
            pointer-events: none;
            box-shadow: inset 0 0 90px rgba(0,0,0,.52);
            background: transparent;
        }}
        .fv-hero-copy {{
            position: relative;
            z-index: 1;
            width: min(610px, 62%);
            padding: clamp(2rem, 4vw, 3.75rem);
        }}
        .fv-hero h1 {{
            font-size: clamp(2.75rem, 4.6vw, 4.65rem) !important;
            line-height: .96 !important;
            margin: 0 0 1.05rem !important;
            max-width: 780px;
            text-wrap: balance;
        }}
        .fv-hero p {{
            max-width: 560px;
            margin: 0;
            color: #bdc0be;
            font-size: clamp(1rem, 1.45vw, 1.25rem);
        }}

        .fv-page-head {{
            position: relative;
            overflow: hidden;
            min-height: 560px;
            height: clamp(560px, 66vh, 760px);
            display: flex;
            align-items: center;
            padding: clamp(1.75rem, 3.4vw, 3rem);
            margin-bottom: 1.25rem;
            border: 1px solid var(--fv-line);
            border-radius: 8px;
            background:#0d1011;
            box-shadow: inset 0 1px rgba(255,255,255,.04), 0 18px 40px rgba(0,0,0,.22);
            isolation:isolate;
        }}
        .fv-page-head:before {{ content:""; position:absolute; inset:0; z-index:-1; background:linear-gradient(90deg, rgba(7,9,10,.98) 0%, rgba(7,9,10,.80) 48%, rgba(7,9,10,.18) 100%); }}
        .fv-page-head:after {{ content:""; position:absolute; inset:0; z-index:0; pointer-events:none; box-shadow:inset 0 0 85px rgba(0,0,0,.5); background:linear-gradient(112deg, transparent 58%, rgba(226,163,99,.08) 67%, transparent 75%); }}
        .fv-page-head-media {{ position:absolute; inset:0; z-index:-2; width:100%; height:100%; object-fit:cover; object-position:62% center; filter:saturate(.82) contrast(1.08) brightness(.82); transition:transform 1.15s cubic-bezier(.2,.7,.2,1), filter .6s ease; }}
        .fv-page-head img.fv-page-head-media {{ width:100% !important; height:100% !important; object-fit:cover !important; }}
        .fv-page-head.analytics .fv-page-head-media {{ object-position:72% 56%; }}
        .fv-page-head.methodology .fv-page-head-media {{ object-position:64% 52%; }}
        .fv-page-head:hover .fv-page-head-media {{ transform:scale(1.045); filter:saturate(.96) contrast(1.1) brightness(.87); }}
        .fv-page-head > div {{ position:relative; z-index:1; max-width:760px; }}
        .fv-page-head.compact {{ min-height:560px; }}
        .fv-page-head h1 {{ font-size: clamp(2.25rem, 3.8vw, 3.8rem) !important; line-height: 1 !important; margin: 0 0 .55rem !important; }}
        .fv-page-head p {{ color: #b4b8b5; font-size: 1rem; line-height:1.55; margin: 0; max-width: 720px; }}
        .fv-page-head .fv-eyebrow {{ margin-bottom:.65rem; }}

        .fv-section-title {{ margin: 2rem 0 .9rem; }}
        .fv-section-title h2 {{ font-size: clamp(1.7rem, 2.5vw, 2.5rem) !important; margin: 0 0 .55rem !important; }}
        .fv-section-title p {{ max-width: 720px; color: var(--fv-muted); margin: 0; }}

        .fv-footer {{
            display:grid;
            grid-template-columns:minmax(250px,1fr) minmax(300px,1.35fr) auto;
            align-items:center;
            gap:2rem;
            margin-top:3.5rem;
            padding:2rem 0 1rem;
            border-top:1px solid rgba(228,224,214,.13);
            color:#7f8582;
        }}
        .fv-footer-brand {{ display:flex; align-items:center; gap:.75rem; }}
        .fv-footer-brand img {{ width:34px; height:34px; }}
        .fv-footer-brand strong {{ display:block; color:#e9e6df; font-size:.95rem; letter-spacing:-.02em; }}
        .fv-footer-brand span {{ display:block; margin-top:.12rem; font-size:.65rem; letter-spacing:.14em; text-transform:uppercase; }}
        .fv-footer p {{ margin:0; max-width:520px; color:#8e9390; font-size:.82rem; line-height:1.6; }}
        .fv-footer small {{ color:#676c69; font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; white-space:nowrap; }}

        .fv-panel {{
            background: linear-gradient(145deg, rgba(20,24,26,.96), rgba(12,15,16,.98));
            border: 1px solid var(--fv-line);
            border-radius: var(--fv-radius);
            padding: 1.35rem;
            min-height: 100%;
        }}
        .fv-panel-label {{
            color: #c8cac7;
            font-size: .76rem;
            font-weight: 650;
            letter-spacing: .13em;
            text-transform: uppercase;
            margin-bottom: .72rem;
        }}

        .fv-spec-row {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            margin-top: 1rem;
            border-top: 1px solid var(--fv-line);
            border-bottom: 1px solid var(--fv-line);
        }}
        .fv-spec {{ padding: 1.25rem 1.2rem; border-right: 1px solid var(--fv-line); }}
        .fv-spec:last-child {{ border-right: 0; }}
        .fv-spec strong {{ display: block; font-size: .98rem; font-weight: 600; color: #e8e6df; margin-bottom: .32rem; }}
        .fv-spec span {{ color: #858987; font-size: .82rem; }}

        .fv-overview-workflow {{
            display:grid;
            grid-template-columns:repeat(3,1fr);
            margin-top:1rem;
            border-top:1px solid var(--fv-line);
            border-bottom:1px solid var(--fv-line);
        }}
        .fv-overview-workflow > div {{ position:relative; min-height:170px; padding:1.55rem 1.4rem; border-right:1px solid var(--fv-line); overflow:hidden; }}
        .fv-overview-workflow > div:last-child {{ border-right:0; }}
        .fv-overview-workflow > div:after {{ content:""; position:absolute; left:0; bottom:0; width:0; height:2px; background:var(--fv-bronze); transition:width .35s ease; }}
        .fv-overview-workflow > div:hover:after {{ width:100%; }}
        .fv-overview-workflow i {{ display:grid; place-items:center; width:36px; height:36px; margin-bottom:1.1rem; color:var(--fv-bronze-soft); border:1px solid rgba(200,121,50,.3); border-radius:50%; background:rgba(200,121,50,.07); }}
        .fv-overview-workflow strong {{ display:block; color:#eeeae2; font-size:1.02rem; font-weight:600; margin-bottom:.38rem; }}
        .fv-overview-workflow span {{ display:block; max-width:340px; color:#858b87; font-size:.84rem; line-height:1.65; }}
        .fv-overview-note {{ display:flex; align-items:center; justify-content:space-between; gap:2rem; padding:1.35rem 0; color:#8b908d; font-size:.82rem; }}
        .fv-overview-note strong {{ color:#d9d6cf; font-weight:560; }}

        .fv-empty {{
            min-height: 138px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            border: 1px dashed rgba(222,218,207,.20);
            border-radius: var(--fv-radius);
            padding: 1.5rem;
            background: rgba(255,255,255,.012);
            overflow: hidden;
            position: relative;
        }}
        .fv-empty.inspection {{ min-height: 158px; background-image: linear-gradient(90deg, rgba(12,15,16,.96), rgba(12,15,16,.72)), url('{inspection}'); background-size: auto, min(620px, 70%); background-position: center, 93% center; background-repeat: no-repeat; align-items: flex-start; text-align: left; }}
        .fv-empty.inspection .fv-empty-icon {{ display:none; }}
        .fv-empty.inspection p {{ max-width: 420px; }}
        .fv-empty-icon {{ color: #777c79; margin-bottom: .8rem; }}
        .fv-empty strong {{ font-size: 1.05rem; font-weight: 580; color: #d7d5cf; }}
        .fv-empty p {{ color: #8f9491; max-width: 480px; font-size: .9rem; margin: .45rem 0 0; }}

        .fv-status {{
            display: flex;
            align-items: center;
            gap: .65rem;
            color: #aeb1af;
            font-size: .84rem;
            padding: .72rem .9rem;
            background: #101315;
            border: 1px solid var(--fv-line);
            border-radius: var(--fv-radius);
        }}
        .fv-status-dot {{ width: 7px; height: 7px; border-radius: 50%; background: #777; box-shadow: 0 0 0 4px rgba(119,119,119,.10); }}
        .fv-status.ready .fv-status-dot {{ background: var(--fv-green); box-shadow: 0 0 0 4px rgba(120,165,142,.10); }}

        .fv-output-title {{ display:flex; align-items:baseline; justify-content:space-between; margin:1.6rem 0 .75rem; border-bottom:1px solid var(--fv-line); padding-bottom:.65rem; }}
        .fv-output-title span {{ color:#eeeae2; font-size:1.35rem; font-weight:600; letter-spacing:-.02em; }}
        .fv-output-title small {{ color:#747a77; font-size:.74rem; letter-spacing:.12em; text-transform:uppercase; }}
        .fv-inspection-rule {{ height:1px; background:linear-gradient(90deg, var(--fv-bronze), var(--fv-line) 20%, transparent); margin:.8rem 0 .9rem; }}
        .fv-runtime-note {{ color:#8f9491; font-size:.82rem; line-height:1.5; }}

        .fv-result {{
            display:grid;
            grid-template-columns:minmax(260px, 1.7fr) repeat(3, minmax(120px, .8fr));
            align-items:center;
            gap:1.35rem;
            padding:1.7rem 1.9rem;
            border-left: 3px solid var(--fv-bronze);
            background: linear-gradient(100deg, rgba(200,121,50,.12), rgba(20,24,26,.96) 38%);
            border-top: 1px solid var(--fv-line);
            border-right: 1px solid var(--fv-line);
            border-bottom: 1px solid var(--fv-line);
            position: relative;
            overflow: hidden;
        }}
        .fv-result:after {{ content:""; position:absolute; inset:0 auto 0 -35%; width:28%; pointer-events:none; background:linear-gradient(90deg, transparent, rgba(255,255,255,.055), transparent); transform:skewX(-12deg); animation:fv-metal-sweep .7s .12s ease-out both; }}
        .fv-result-label {{ color: var(--fv-muted); font-size: .78rem; letter-spacing: .13em; text-transform: uppercase; }}
        .fv-result.defect {{ border-left-color:var(--fv-red); background:linear-gradient(100deg, rgba(195,109,99,.12), rgba(20,24,26,.96) 38%); }}
        .fv-result.clear {{ border-left-color:var(--fv-green); background:linear-gradient(100deg, rgba(120,165,142,.10), rgba(20,24,26,.96) 38%); }}
        .fv-result-value {{ font-size:clamp(2rem, 3.5vw, 3.35rem); line-height:1; font-weight:620; letter-spacing:-.045em; margin:.45rem 0 0; }}
        .fv-result-stat {{ border-left:1px solid var(--fv-line); padding-left:1.15rem; min-height:3.3rem; display:flex; flex-direction:column; justify-content:center; }}
        .fv-result-stat span {{ color:#7f8582; font-size:.74rem; text-transform:uppercase; letter-spacing:.11em; }}
        .fv-result-stat strong {{ color:#e2e1db; font-size:1rem; font-weight:600; margin-top:.3rem; }}
        .fv-confidence-track {{ height:3px; background:#181c1e; overflow:hidden; }}
        .fv-confidence-track span {{ display:block; height:100%; background:linear-gradient(90deg, #8d5426, #dda05f); }}

        .fv-flow {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 0; margin: 1.5rem 0 2.2rem; }}
        .fv-flow-step {{ position: relative; padding: 1.25rem 1.1rem; border-top: 1px solid var(--fv-line-strong); }}
        .fv-flow-step:before {{ content: ""; position: absolute; top: -4px; left: 0; width: 7px; height: 7px; border-radius: 50%; background: var(--fv-bronze); }}
        .fv-flow-step strong {{ display: block; color: #e5e3dc; font-size: .9rem; margin-bottom: .4rem; }}
        .fv-flow-step span {{ color: #929795; font-size: .84rem; line-height: 1.55; }}

        .fv-stage {{ display: grid; grid-template-columns: 68px 1fr; gap: 1.25rem; padding: 1.45rem 0; border-top: 1px solid var(--fv-line); }}
        .fv-stage-index {{ color: var(--fv-bronze-soft); font-size: .78rem; letter-spacing: .13em; padding-top: .2rem; }}
        .fv-stage h3 {{ font-size: 1.15rem !important; margin: 0 0 .45rem !important; }}
        .fv-stage p {{ color: #949895; margin: 0; max-width: 820px; font-size: .9rem; }}

        .fv-method-note {{ display:flex; gap:1.25rem; align-items:baseline; border-top:1px solid var(--fv-line); padding:1.2rem 0; }}
        .fv-method-note strong {{ color:#e8e6df; font-weight:600; white-space:nowrap; }}
        .fv-method-note span {{ color:#929795; line-height:1.65; }}
        .fv-method-grid {{ display:grid; grid-template-columns:1fr 1fr; border-top:1px solid var(--fv-line); margin-top:.4rem; }}
        .fv-method-grid > div {{ padding:1.2rem 1.1rem 1.2rem 0; }}
        .fv-method-grid > div + div {{ border-left:1px solid var(--fv-line); padding-left:1.35rem; }}
        .fv-method-grid strong {{ display:block; color:#e1dfd8; margin-bottom:.35rem; }}
        .fv-method-grid span {{ color:#929795; line-height:1.6; font-size:.9rem; }}

        .fv-method-pipeline {{ display:grid; grid-template-columns:repeat(7,1fr); gap:0; margin:1.2rem 0 2rem; border:1px solid var(--fv-line); background:rgba(12,15,16,.74); overflow:hidden; }}
        .fv-method-node {{ position:relative; display:grid; align-content:center; min-height:118px; padding:1rem; border-right:1px solid var(--fv-line); transition:background .2s ease, transform .2s ease; }}
        .fv-method-node:last-child {{ border-right:0; }}
        .fv-method-node:after {{ content:""; position:absolute; top:50%; right:-5px; z-index:2; width:8px; height:8px; border-top:1px solid var(--fv-bronze); border-right:1px solid var(--fv-bronze); transform:rotate(45deg); background:#0d1011; }}
        .fv-method-node:last-child:after {{ display:none; }}
        .fv-method-node:hover {{ background:rgba(200,121,50,.065); transform:translateY(-2px); }}
        .fv-method-node i {{ color:var(--fv-bronze-soft); height:22px; margin-bottom:.55rem; }}
        .fv-method-node strong {{ color:#ece8df; font-size:.9rem; }}
        .fv-method-node span {{ color:#737976; font-size:.72rem; margin-top:.22rem; }}

        .fv-method-section {{ margin:0 0 1rem; padding:clamp(1.3rem,2.7vw,2.2rem); border:1px solid var(--fv-line); background:linear-gradient(145deg,rgba(18,22,24,.95),rgba(10,13,14,.96)); box-shadow:inset 0 1px rgba(255,255,255,.025); }}
        .fv-method-section-head {{ display:flex; align-items:center; gap:.85rem; margin-bottom:1.4rem; }}
        .fv-method-section-head > i {{ display:grid; place-items:center; width:46px; height:46px; color:var(--fv-bronze-soft); border:1px solid rgba(200,121,50,.35); background:rgba(200,121,50,.07); }}
        .fv-method-section-head small,.fv-cv-copy > small {{ display:block; color:var(--fv-bronze-soft); font-size:.68rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; margin-bottom:.18rem; }}
        .fv-method-section h2,.fv-cv-section h2 {{ margin:0 !important; font-size:clamp(1.4rem,2vw,2rem) !important; }}
        .fv-method-foundation {{ display:grid; grid-template-columns:1.5fr 1fr; gap:1.5rem; align-items:stretch; }}
        .fv-data-map {{ display:grid; grid-template-columns:1fr auto 1fr auto 1fr; align-items:center; gap:.65rem; }}
        .fv-data-map > div {{ min-height:104px; display:flex; flex-direction:column; justify-content:center; padding:1rem; border:1px solid var(--fv-line); background:#0c0f10; }}
        .fv-data-map > div.accent {{ border-color:rgba(200,121,50,.45); background:linear-gradient(145deg,rgba(200,121,50,.12),rgba(12,15,16,.94)); }}
        .fv-data-map span {{ color:#858b88; font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; }}
        .fv-data-map strong {{ color:#eeeae1; font-size:1.55rem; margin-top:.35rem; }}
        .fv-data-map b {{ color:#777d79; font-size:.64rem; font-weight:600; writing-mode:vertical-rl; text-transform:uppercase; letter-spacing:.08em; }}
        .fv-method-brief {{ padding:1.15rem 1.2rem; border-left:2px solid var(--fv-bronze); background:rgba(255,255,255,.018); }}
        .fv-method-brief strong {{ color:#e7e3da; }}
        .fv-method-brief p {{ color:#939996; font-size:.86rem; margin:.5rem 0 .8rem; }}
        .fv-method-brief span {{ display:inline-block; margin:.25rem .35rem 0 0; padding:.28rem .48rem; color:#aeb3b0; font-size:.7rem; border:1px solid var(--fv-line); }}

        .fv-preprocess-flow {{ display:grid; grid-template-columns:1fr 34px 1fr 34px 1fr 34px 1fr; align-items:center; }}
        .fv-preprocess-flow > div {{ min-height:94px; display:flex; flex-direction:column; justify-content:center; padding:1rem; border:1px solid var(--fv-line); background:#0c0f10; }}
        .fv-preprocess-flow strong {{ color:#e4e1d9; }} .fv-preprocess-flow span {{ color:#858b88; font-size:.8rem; margin-top:.28rem; }}
        .fv-preprocess-flow em {{ height:1px; background:linear-gradient(90deg,var(--fv-bronze),rgba(200,121,50,.18)); }}
        .fv-method-callout {{ display:grid; grid-template-columns:auto 1fr; gap:1rem; align-items:center; margin-top:1rem; padding:.85rem 1rem; background:rgba(200,121,50,.055); border-left:2px solid var(--fv-bronze); }}
        .fv-method-callout strong {{ color:var(--fv-bronze-soft); font-size:1.15rem; }} .fv-method-callout span {{ color:#969b98; font-size:.84rem; }}

        .fv-architecture-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:.7rem; }}
        .fv-architecture-grid article {{ position:relative; min-height:210px; padding:1.15rem; border:1px solid var(--fv-line); background:#0c0f10; overflow:hidden; transition:transform .22s ease,border-color .22s ease; }}
        .fv-architecture-grid article:hover {{ transform:translateY(-3px); border-color:rgba(200,121,50,.42); }}
        .fv-architecture-grid article:last-child {{ background:linear-gradient(145deg,rgba(200,121,50,.11),#0c0f10 65%); }}
        .fv-architecture-icon {{ color:var(--fv-bronze-soft); margin-bottom:1rem; }}
        .fv-architecture-grid small {{ color:#a66f3e; font-size:.65rem; letter-spacing:.14em; text-transform:uppercase; }}
        .fv-architecture-grid h3 {{ font-size:1.08rem !important; margin:.3rem 0 .55rem !important; }}
        .fv-architecture-grid p {{ color:#8e9491; font-size:.82rem; line-height:1.55; margin:0; }}

        .fv-training-track {{ display:grid; grid-template-columns:repeat(4,1fr); border-top:1px solid var(--fv-line-strong); }}
        .fv-training-track > div {{ position:relative; padding:1.25rem 1rem 0; }}
        .fv-training-track > div:before {{ content:""; position:absolute; top:-4px; left:1rem; width:7px; height:7px; border-radius:50%; background:var(--fv-bronze); box-shadow:0 0 0 5px rgba(200,121,50,.10); }}
        .fv-training-track span {{ color:#a66f3e; font-size:.67rem; letter-spacing:.12em; }}
        .fv-training-track strong {{ display:block; color:#e1ded6; margin:.38rem 0; }}
        .fv-training-track p {{ color:#888e8b; font-size:.8rem; line-height:1.55; margin:0; }}
        .fv-evaluation-flow {{ display:grid; grid-template-columns:repeat(4,1fr); }}
        .fv-evaluation-flow > div {{ padding:1rem; border-left:1px solid var(--fv-line); }}
        .fv-evaluation-flow > div:first-child {{ border-left:0; }}
        .fv-evaluation-flow strong {{ display:block; color:#e3e0d8; font-size:.9rem; }}
        .fv-evaluation-flow span {{ display:block; color:#858b88; font-size:.76rem; margin-top:.3rem; }}

        .fv-cv-section {{ display:grid; grid-template-columns:.85fr 1.15fr; gap:2rem; align-items:center; margin-top:1rem; padding:clamp(1.5rem,3vw,2.5rem); border:1px solid rgba(200,121,50,.30); background:radial-gradient(circle at 10% 20%,rgba(200,121,50,.12),transparent 42%),linear-gradient(135deg,#121617,#090b0c); }}
        .fv-cv-copy p {{ color:#939996; max-width:540px; font-size:.88rem; }}
        .fv-cv-summary {{ display:grid; grid-template-columns:auto 1fr; gap:.1rem .65rem; width:max-content; margin-top:1.1rem; }}
        .fv-cv-summary strong {{ color:#f0ece3; font-size:2rem; line-height:1; }} .fv-cv-summary b {{ color:var(--fv-bronze-soft); font-size:1rem; }} .fv-cv-summary span {{ color:#7f8582; font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; align-self:center; }}
        .fv-fold-chart {{ display:grid; gap:.65rem; padding:1.2rem; border:1px solid var(--fv-line); background:rgba(4,6,7,.46); }}
        .fv-fold-chart > div {{ display:grid; grid-template-columns:55px 1fr 58px; gap:.7rem; align-items:center; }}
        .fv-fold-chart span,.fv-fold-chart strong {{ color:#aeb2af; font-size:.72rem; }} .fv-fold-chart strong {{ color:#e8e4db; text-align:right; }}
        .fv-fold-chart i {{ display:block; height:6px; background:#191d1e; overflow:hidden; }} .fv-fold-chart i b {{ display:block; height:100%; background:linear-gradient(90deg,#8d4a1c,#e2a363); }}
        .fv-fold-chart > small {{ color:#656b68; font-size:.65rem; text-align:right; margin-top:.35rem; }}

        .stButton > button, .stDownloadButton > button {{
            min-height: 2.75rem;
            border-radius: 4px;
            border: 1px solid rgba(213, 137, 68, .75);
            background: linear-gradient(180deg, #bd6f2c, #8f4719);
            color: white;
            font-weight: 620;
            padding: .55rem 1.15rem;
            transition: transform .18s ease, filter .18s ease, box-shadow .18s ease;
            position: relative;
            overflow: hidden;
        }}
        div[data-testid="stButton"]:has(button[kind="primary"]) {{ width:fit-content; margin:.7rem 0 .25rem; }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: #eca65e;
            color: white;
            filter: brightness(1.08);
            box-shadow: 0 8px 24px rgba(169, 88, 28, .22);
            transform: translateY(-1px);
        }}
        .stButton > button:focus {{ box-shadow: 0 0 0 2px rgba(200,121,50,.28); }}
        .stButton > button:active {{ transform: translateY(0) scale(.985); box-shadow: 0 3px 10px rgba(0,0,0,.28); }}
        .stButton > button:disabled {{ filter:saturate(.5); opacity:.48; transform:none; box-shadow:none; }}

        [data-testid="stFileUploader"] {{
            border: 1px solid var(--fv-line);
            background: linear-gradient(145deg, #121517, #0d1011);
            border-radius: var(--fv-radius);
            padding: .6rem;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background: transparent;
            border: 1px dashed rgba(226,218,204,.25);
            min-height: 92px;
            transition: border-color .18s ease, background .18s ease, box-shadow .18s ease;
        }}
        [data-testid="stFileUploaderDropzone"]:hover {{ border-color:rgba(226,163,99,.52); background:rgba(200,121,50,.035); box-shadow:inset 0 0 0 1px rgba(200,121,50,.08); }}
        [data-testid="stFileUploaderDropzoneInstructions"] span {{ color: #d5d3cd; }}

        [data-baseweb="select"] > div, [data-testid="stNumberInput"] input {{
            background: #111416 !important;
            border-color: var(--fv-line-strong) !important;
            border-radius: 3px !important;
        }}
        [data-testid="stExpander"] {{ border:1px solid var(--fv-line); border-radius:var(--fv-radius); background:rgba(14,17,18,.6); margin-top:1.2rem; }}
        [data-testid="stExpander"] summary {{ font-weight:600; color:#d9d7d0; min-height:3.15rem; }}
        [data-testid="stSpinner"] {{ padding:1.4rem; border:1px solid var(--fv-line); background:linear-gradient(90deg, rgba(200,121,50,.06), rgba(16,19,21,.92)); border-radius:var(--fv-radius); }}
        [data-testid="stSpinner"]:after {{ content:""; display:block; height:2px; margin-top:.7rem; background:linear-gradient(90deg, transparent, var(--fv-bronze-soft), transparent); background-size:45% 100%; background-repeat:no-repeat; animation:fv-scan 1.05s ease-in-out infinite; }}
        .fv-provenance {{ color:#8e9491; font-size:.86rem; padding:.2rem 0 .8rem; }}

        [data-testid="stDataFrame"] {{ border: 1px solid var(--fv-line); border-radius: 3px; }}
        [data-testid="stImage"] img {{ border-radius: 3px; border: 1px solid var(--fv-line); }}
        [data-testid="stAlert"] {{ border-radius: 3px; border: 1px solid var(--fv-line); background: #111416; }}

        hr {{ border-color: var(--fv-line) !important; }}

        .fv-reveal {{ animation:fv-reveal .4s cubic-bezier(.2,.75,.2,1) both; }}
        @supports (animation-timeline: view()) {{
            .fv-scroll-reveal {{ animation:fv-scroll-reveal linear both; animation-timeline:view(); animation-range:entry 8% cover 28%; }}
        }}
        @keyframes fv-page-in {{ from {{ opacity:0; transform:translateY(5px); }} to {{ opacity:1; transform:none; }} }}
        @keyframes fv-reveal {{ from {{ opacity:0; transform:translateY(8px); }} to {{ opacity:1; transform:none; }} }}
        @keyframes fv-scroll-reveal {{ from {{ opacity:.2; transform:translateY(16px); }} to {{ opacity:1; transform:none; }} }}
        @keyframes fv-metal-sweep {{ from {{ left:-35%; }} to {{ left:125%; }} }}
        @keyframes fv-scan {{ 0%,100% {{ background-position:-60% 0; }} 50% {{ background-position:140% 0; }} }}

        @media (max-width: 900px) {{
            [data-testid="stMainBlockContainer"] {{ padding: .7rem 1.2rem 3rem; }}
            [data-testid="stHorizontalBlock"]:has(.fv-top-brand) {{ grid-template-columns:1fr; gap:.45rem; position:relative; top:0; padding:.7rem; }}
            [data-testid="stHorizontalBlock"]:has(.fv-top-brand) [role="radiogroup"], [data-testid="stHorizontalBlock"]:has(.fv-top-brand) [data-baseweb="button-group"] {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
            [data-testid="stHorizontalBlock"]:has(.fv-top-brand) button {{ padding:.45rem .65rem; }}
            .fv-top-brand small {{ display:none; }}
            .fv-hero {{ min-height:480px; height:62vh; max-height:650px; background-position:64% center; }}
            .fv-hero-media {{ object-position: 64% center; }}
            .fv-hero-copy {{ width: 100%; padding: 2.2rem; background: linear-gradient(90deg, rgba(5,7,8,.93), rgba(5,7,8,.50), transparent); }}
            .fv-spec-row {{ grid-template-columns: 1fr 1fr; }}
            .fv-spec {{ border-right: 1px solid var(--fv-line); border-bottom: 0; }}
            .fv-spec:last-child {{ border-bottom: 0; }}
            .fv-flow {{ grid-template-columns: 1fr 1fr; gap: .8rem; }}
            .fv-page-head,.fv-page-head.compact {{ min-height:480px; height:62vh; max-height:650px; }}
            .fv-method-pipeline {{ grid-template-columns:repeat(4,1fr); }}
            .fv-method-node {{ border-bottom:1px solid var(--fv-line); }}
            .fv-method-foundation,.fv-cv-section {{ grid-template-columns:1fr; }}
            .fv-data-map {{ grid-template-columns:1fr auto 1fr; }}
            .fv-data-map > div:last-child {{ grid-column:3; }}
            .fv-data-map > b:nth-of-type(2) {{ display:none; }}
            .fv-data-map > div:nth-of-type(3) {{ display:none; }}
            .fv-architecture-grid,.fv-training-track,.fv-evaluation-flow {{ grid-template-columns:repeat(2,1fr); }}
            .fv-result {{ grid-template-columns:1fr 1fr; }}
            .fv-result-main {{ grid-column:1 / -1; }}
        }}

        @media (max-width: 600px) {{
            [data-testid="stMainBlockContainer"] {{ padding:.55rem .8rem 2.5rem; }}
            [data-testid="stSidebar"] {{ display:block !important; width:min(84vw,310px) !important; background:linear-gradient(180deg,#0e1112,#080a0b); border-right:1px solid var(--fv-line); }}
            [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {{ display:flex !important; position:fixed !important; top:.72rem !important; left:.65rem !important; z-index:1000000 !important; }}
            [data-testid="stSidebar"] [data-testid="stSidebarContent"] {{ padding:1.2rem .9rem; }}
            [data-testid="stSidebar"] .fv-top-brand {{ padding:.3rem .2rem 1rem; border-bottom:1px solid var(--fv-line); margin-bottom:.8rem; }}
            [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {{ display:none; }}
            [data-testid="stSidebar"] [role="radiogroup"] {{ gap:.38rem; }}
            [data-testid="stSidebar"] [role="radiogroup"] label {{ min-height:2.8rem; padding:.62rem .75rem; border:1px solid transparent; border-radius:4px; color:#b6bab7; }}
            [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ color:#fff; border-color:rgba(200,121,50,.42); background:linear-gradient(90deg,rgba(171,94,34,.35),rgba(109,62,28,.13)); }}
            [data-testid="stHorizontalBlock"]:has(.fv-top-brand) {{ margin-bottom:.8rem; grid-template-columns:1fr; padding-left:3.2rem; }}
            [data-testid="stHorizontalBlock"]:has(.fv-top-brand) > [data-testid="stColumn"]:nth-child(2) {{ display:none !important; }}
            .fv-top-brand img {{ width:32px; height:32px; }}
            .fv-top-brand strong {{ font-size:.98rem; }}
            .fv-hero {{ min-height:430px; height:58vh; max-height:540px; }}
            .fv-hero h1 {{ font-size: 2.55rem !important; }}
            .fv-hero-copy {{ padding:1.5rem; background:linear-gradient(90deg, rgba(5,7,8,.97), rgba(5,7,8,.72) 58%, rgba(5,7,8,.18)); }}
            .fv-page-head, .fv-page-head.compact {{ min-height:410px; height:55vh; max-height:520px; padding:1.35rem; }}
            .fv-page-head-media {{ object-position:68% center; }}
            .fv-page-head h1 {{ font-size:2.15rem !important; }}
            .fv-page-head p {{ font-size:.94rem; max-width:92%; }}
            .fv-spec-row {{ grid-template-columns:1fr; }}
            .fv-overview-workflow {{ grid-template-columns:1fr; }}
            .fv-overview-workflow > div {{ min-height:0; border-right:0; border-bottom:1px solid var(--fv-line); }}
            .fv-overview-workflow > div:last-child {{ border-bottom:0; }}
            .fv-overview-note {{ align-items:flex-start; flex-direction:column; gap:.4rem; }}
            .fv-spec {{ border-right:0; border-bottom:1px solid var(--fv-line); padding:1rem .9rem; }}
            .fv-flow {{ grid-template-columns: 1fr; }}
            .fv-flow-step {{ padding:.95rem .7rem .95rem 1rem; }}
            .fv-stage {{ grid-template-columns: 1fr; gap: .4rem; }}
            .fv-result {{ grid-template-columns:1fr; padding:1.35rem; }}
            .fv-result-stat {{ border-left:0; border-top:1px solid var(--fv-line); padding: .8rem 0 0; }}
            .fv-output-title {{ align-items:flex-start; flex-direction:column; gap:.35rem; }}
            .fv-output-title {{ margin-top:1rem; }}
            .fv-output-title small {{ display:none; }}
            .fv-runtime-note {{ display:none; }}
            .fv-empty {{ min-height:120px; padding:1.15rem; }}
            .fv-empty.inspection {{ min-height:132px; background-size:auto, 105%; background-position:center, 145% center; }}
            .fv-method-note {{ align-items:flex-start; flex-direction:column; gap:.45rem; }}
            .fv-method-grid {{ grid-template-columns:1fr; }}
            .fv-method-grid > div {{ padding:1rem 0; }}
            .fv-method-grid > div + div {{ border-left:0; border-top:1px solid var(--fv-line); padding-left:0; }}
            .fv-method-pipeline {{ grid-template-columns:repeat(2,1fr); }}
            .fv-method-node {{ min-height:102px; }}
            .fv-method-foundation,.fv-data-map,.fv-preprocess-flow,.fv-architecture-grid,.fv-training-track,.fv-evaluation-flow,.fv-cv-section {{ grid-template-columns:1fr; }}
            .fv-data-map > b,.fv-preprocess-flow em {{ width:1px; height:22px; justify-self:center; writing-mode:horizontal-tb; }}
            .fv-data-map > div:nth-of-type(3) {{ display:flex; grid-column:auto; }}
            .fv-data-map > b:nth-of-type(2) {{ display:block; }}
            .fv-architecture-grid article {{ min-height:0; }}
            .fv-training-track {{ border-top:0; }}
            .fv-training-track > div {{ padding:1rem 0 1rem 1.2rem; border-left:1px solid var(--fv-line-strong); }}
            .fv-training-track > div:before {{ top:1.3rem; left:-4px; }}
            .fv-evaluation-flow > div {{ border-left:0; border-top:1px solid var(--fv-line); padding:.85rem 0; }}
            .fv-fold-chart {{ padding:1rem .8rem; }}
            [data-testid="stPlotlyChart"] {{ margin-left:-.35rem; margin-right:-.35rem; }}
            .fv-footer {{ grid-template-columns:1fr; gap:1rem; margin-top:2.5rem; padding-top:1.5rem; }}
            .fv-footer small {{ white-space:normal; }}
        }}

        @media (prefers-reduced-motion: reduce) {{
            *, *:before, *:after {{ animation-duration:.01ms !important; animation-iteration-count:1 !important; scroll-behavior:auto !important; transition-duration:.01ms !important; }}
            .fv-hero-media {{ display:none; }}
            .fv-page-head-media {{ transform:none !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def topbar_brand() -> None:
    mark = image_data_uri("foundryvision-mark.svg")
    st.markdown(
        f"""
        <div class="fv-top-brand">
            <img src="{mark}" width="38" height="38" alt="">
            <div>
                <strong>FoundryVision <span>AI</span></strong>
                <small>Industrial casting intelligence</small>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def footer() -> None:
    """Render a restrained application footer that closes every page."""
    mark = image_data_uri("foundryvision-mark.svg")
    st.markdown(
        f"""
        <footer class="fv-footer">
            <div class="fv-footer-brand">
                <img src="{mark}" width="34" height="34" alt="">
                <div><strong>FoundryVision AI</strong><span>Industrial inspection intelligence</span></div>
            </div>
            <p>Offline-ready casting defect classification supported by measured evaluation evidence and a controlled deep-learning workflow.</p>
            <small>Precision in every casting</small>
        </footer>
        """,
        unsafe_allow_html=True,
    )


def hero() -> None:
    poster = media_data_uri("molten-iron-hero.webp")
    video = media_data_uri("foundryvision-hero.mp4")
    video_markup = (
        f'''<video class="fv-hero-media" autoplay muted loop playsinline preload="auto"
                   poster="{poster}" aria-hidden="true">
                <source src="{video}" type="video/mp4">
            </video>'''
        if video
        else ""
    )
    st.markdown(
        f"""
        <section class="fv-hero" style="background-image:url('{poster}')">
            {video_markup}
            <div class="fv-hero-copy">
                <div class="fv-eyebrow">Industrial vision intelligence</div>
                <h1>Precision in every casting.</h1>
                <p>A focused deep-learning workspace for classifying casting defects, comparing model behavior, and turning experimental results into inspection decisions.</p>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def media_carousel() -> None:
    """Render an automatic, locally sourced manufacturing sequence."""
    slides = (
        ("automotive-line.webp", "Automotive manufacturing", "Body shell production"),
        ("brake-rotor.webp", "Precision braking", "Machined brake assembly"),
        ("machine-vision.webp", "Machine vision", "Camera-guided inspection"),
        ("pump-impeller.webp", "Rotating components", "Cast pump impeller"),
        ("casting-housing.webp", "Casting geometry", "Machined industrial housing"),
        ("optical-inspection.webp", "Optical verification", "In-line surface inspection"),
        ("automotive-assembly.webp", "Automotive assembly", "Robotic chassis integration"),
    )
    figures = "".join(
        f'''<figure class="slide {'active' if index == 0 else ''}" data-index="{index}">
                <img src="{media_data_uri(filename)}" alt="{escape(title)}" {'fetchpriority="high"' if index == 0 else 'loading="lazy"'} decoding="async">
                <figcaption><span>{escape(kicker)}</span><strong>{escape(title)}</strong></figcaption>
            </figure>'''
        for index, (filename, kicker, title) in enumerate(slides)
    )
    st.iframe(
        f"""
        <div class="carousel" tabindex="0" aria-roledescription="carousel" aria-label="Industrial inspection environments">
            <div class="viewport">{figures}</div>
            <div class="carousel-arrows">
                <button type="button" class="previous" data-direction="previous" aria-label="Previous image">&#8592;</button>
                <button type="button" class="next" data-direction="next" aria-label="Next image">&#8594;</button>
            </div>
        </div>
        <style>
            *{{box-sizing:border-box}} html,body{{margin:0;background:transparent;color:#f1efe9;font-family:"Segoe UI Variable","Segoe UI",Arial,sans-serif}}
            .carousel{{position:relative;overflow:hidden;border:1px solid rgba(228,224,214,.16);border-radius:8px;background:#0d1011;box-shadow:0 24px 64px rgba(0,0,0,.34);outline:none;transition:border-color .25s ease,box-shadow .25s ease}}
            .viewport{{position:relative;height:460px;overflow:hidden}}
            .slide{{position:absolute;inset:0;margin:0;opacity:0;pointer-events:none;transition:opacity .8s cubic-bezier(.2,.7,.2,1)}}
            .slide.active{{opacity:1;pointer-events:auto;z-index:1}}
            .slide img{{width:100%;height:100%;object-fit:cover;transform:scale(1.01);filter:saturate(.84) contrast(1.06) brightness(.9);transition:transform .75s cubic-bezier(.2,.75,.2,1),filter .45s ease}}
            .slide.active img{{animation:fv-ken-burns 5s linear both}}
            .slide:after{{content:"";position:absolute;inset:0;background:linear-gradient(180deg,transparent 35%,rgba(5,7,8,.9) 100%),linear-gradient(90deg,rgba(5,7,8,.32),transparent 52%);transition:background .45s ease}}
            figcaption{{position:absolute;z-index:2;left:clamp(1.2rem,3vw,2.4rem);bottom:clamp(1.2rem,3vw,2.2rem);display:grid;gap:.35rem;transform:translateY(5px);transition:transform .4s cubic-bezier(.2,.75,.2,1)}}
            figcaption span{{color:#dea05f;font-size:.72rem;font-weight:650;letter-spacing:.16em;text-transform:uppercase}}
            figcaption strong{{font-size:clamp(1.55rem,3vw,2.5rem);font-weight:520;letter-spacing:-.035em}}
            .carousel-arrows{{position:absolute;inset:0;z-index:4;pointer-events:none}}
            .carousel-arrows button{{position:absolute;top:50%;display:grid;place-items:center;width:48px;height:48px;padding:0;border:1px solid rgba(238,232,220,.28);border-radius:50%;background:rgba(8,11,12,.64);backdrop-filter:blur(12px);color:#f0ede6;font-size:1.25rem;line-height:1;cursor:pointer;pointer-events:auto;box-shadow:0 10px 28px rgba(0,0,0,.32);transform:translateY(-50%);transition:border-color .2s ease,background .2s ease,transform .2s ease,opacity .2s ease}}
            .carousel-arrows .previous{{left:18px}}.carousel-arrows .next{{right:18px}}
            .carousel-arrows button:hover{{border-color:rgba(226,163,99,.78);background:rgba(139,74,28,.72);transform:translateY(-50%) scale(1.06)}}
            .carousel:hover{{border-color:rgba(226,163,99,.62);box-shadow:0 32px 80px rgba(0,0,0,.5),inset 0 0 0 1px rgba(226,163,99,.12)}}
            .carousel:hover .slide.active img{{animation-play-state:paused;transform:scale(1.095);filter:saturate(1.08) contrast(1.13) brightness(1.02)}}
            .carousel:hover .slide.active:after{{background:linear-gradient(180deg,rgba(5,7,8,.04) 22%,rgba(5,7,8,.82) 100%),linear-gradient(90deg,rgba(5,7,8,.18),transparent 58%)}}
            .carousel:hover figcaption{{transform:translateY(-7px)}}
            @keyframes fv-ken-burns{{from{{transform:scale(1.01)}}to{{transform:scale(1.055)}}}}
            @media(max-width:600px){{.viewport{{height:350px}}.carousel-arrows button{{width:42px;height:42px}}.carousel-arrows .previous{{left:10px}}.carousel-arrows .next{{right:10px}}figcaption{{left:1rem;bottom:1rem}}}}
            @media(prefers-reduced-motion:reduce){{.slide,.slide img,.carousel-arrows button{{animation:none!important;transition:none!important}}.slide img{{transform:none!important}}}}
        </style>
        <script>
            (() => {{
                const root = document.querySelector('.carousel');
                const slides = [...root.querySelectorAll('.slide')];
                const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
                let active = 0;
                let timer = null;
                const show = (next) => {{
                    active = (next + slides.length) % slides.length;
                    slides.forEach((slide, index) => slide.classList.toggle('active', index === active));
                }};
                const stop = () => {{ window.clearInterval(timer); timer = null; }};
                const start = () => {{
                    stop();
                    if (!reducedMotion) timer = window.setInterval(() => show(active + 1), 3200);
                }};
                root.querySelector('[data-direction="previous"]').addEventListener('click', () => {{ show(active - 1); start(); }});
                root.querySelector('[data-direction="next"]').addEventListener('click', () => {{ show(active + 1); start(); }});
                root.addEventListener('mouseenter', stop);
                root.addEventListener('mouseleave', start);
                root.addEventListener('focusin', stop);
                root.addEventListener('focusout', (event) => {{ if (!root.contains(event.relatedTarget)) start(); }});
                root.addEventListener('keydown', (event) => {{
                    if (event.key === 'ArrowLeft') {{ event.preventDefault(); show(active - 1); }}
                    if (event.key === 'ArrowRight') {{ event.preventDefault(); show(active + 1); }}
                }});
                const resize = () => window.parent.postMessage({{isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:document.documentElement.scrollHeight}}, '*');
                window.addEventListener('resize', resize);
                window.setTimeout(resize, 80);
                start();
            }})();
        </script>
        """,
        width="stretch",
        height="content",
        tab_index=0,
        alt="Automatic carousel of industrial manufacturing and inspection environments",
    )


def page_header(
    title: str,
    description: str,
    eyebrow: str,
    *,
    compact: bool = False,
    variant: str = "metal",
) -> None:
    classes = f"fv-page-head {'compact ' if compact else ''}{variant} fv-reveal"
    visual = {
        "metal": ("machine-vision.webp", "Industrial inspection camera over a production line"),
        "analytics": ("molten-iron-hero.webp", "Molten iron pouring into an industrial sand mold"),
        "methodology": ("casting-housing.webp", "Finished cast-metal industrial housings"),
    }.get(variant, ("machine-vision.webp", "Industrial inspection system"))
    image = media_data_uri(visual[0])
    st.markdown(
        f"""
        <section class="{classes}">
            <img class="fv-page-head-media" src="{image}" alt="{escape(visual[1])}">
            <div>
                <div class="fv-eyebrow">{escape(eyebrow)}</div>
                <h1>{escape(title)}</h1>
                <p>{escape(description)}</p>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str, description: str) -> None:
    st.markdown(
        f'<div class="fv-section-title"><h2>{escape(title)}</h2><p>{escape(description)}</p></div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, message: str, icon_name: str = "image") -> None:
    classes = "fv-empty inspection" if icon_name == "inspection" else "fv-empty"
    st.markdown(
        f"""
        <div class="{classes}">
            <div class="fv-empty-icon">{icon(icon_name, 42)}</div>
            <strong>{escape(title)}</strong>
            <p>{escape(message)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def artifact_status(ready: bool, text: str) -> None:
    state = "ready" if ready else ""
    st.markdown(
        f'<div class="fv-status {state}"><span class="fv-status-dot"></span>{escape(text)}</div>',
        unsafe_allow_html=True,
    )


def panel_open(label: str) -> None:
    st.markdown(f'<div class="fv-panel"><div class="fv-panel-label">{escape(label)}</div>', unsafe_allow_html=True)


def panel_close() -> None:
    st.markdown("</div>", unsafe_allow_html=True)
