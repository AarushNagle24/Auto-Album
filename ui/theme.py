"""Auto Album's visual style: one stylesheet injected into the Streamlit page.

The look is "liquid glass": a soft, slowly drifting field of color sits behind
everything (tinted from the user's own photos once they are sorted, see
``apply_ambient``), and panels, pills, buttons and the export bar are frosted,
translucent glass with a bright rim and a specular highlight.

Keyed containers (``st.container(key="...")``) get a ``st-key-...`` class,
which is how the stylesheet targets the masthead, upload panel and export bar.
"""

from __future__ import annotations

from collections.abc import Sequence

import streamlit as st

THEME_CSS = """
<style>
/* Registered so the backdrop can fade smoothly from one palette to another. */
@property --amb-1 { syntax: '<color>'; inherits: true; initial-value: #86b9ff; }
@property --amb-2 { syntax: '<color>'; inherits: true; initial-value: #bba6ff; }
@property --amb-3 { syntax: '<color>'; inherits: true; initial-value: #ffb995; }
@property --amb-4 { syntax: '<color>'; inherits: true; initial-value: #86dcc8; }

:root {
    color-scheme: light;
    --paper: #ffffff;
    --ink: #1d1d1f;
    --ink-2: #5d5d63;
    --ink-3: #7c7c84;
    --accent: #0071e3;
    --accent-ring: rgba(0, 113, 227, 0.34);
    --ease-out: cubic-bezier(0.22, 1, 0.36, 1);
    --ease-spring: cubic-bezier(0.34, 1.36, 0.64, 1);

    /* Glass */
    --glass: rgba(246, 247, 250, 0.72);
    --glass-hover: rgba(238, 240, 245, 0.88);
    --glass-thick: rgba(255, 255, 255, 0.58);
    --glass-blur: blur(24px) saturate(190%);
    --glass-shadow: 0 12px 34px rgba(30, 40, 80, 0.10), 0 1px 3px rgba(30, 40, 80, 0.06);
    --glass-inset: inset 0 1px 0 rgba(255, 255, 255, 0.95), inset 0 0 0 1px rgba(20, 30, 60, 0.07);

    --font: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI Variable Text", "Segoe UI",
        system-ui, "Helvetica Neue", Arial, sans-serif;
    --font-display: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI Variable Display",
        "Segoe UI", system-ui, "Helvetica Neue", Arial, sans-serif;

    transition: --amb-1 1.6s var(--ease-out), --amb-2 1.6s var(--ease-out),
        --amb-3 1.6s var(--ease-out), --amb-4 1.6s var(--ease-out);
}

/* ---------- Page and ambient backdrop ---------- */
html, body, .stApp, button, input, textarea,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp li, .stApp small {
    font-family: var(--font) !important;
    -webkit-font-smoothing: antialiased;
}
.stApp { background: var(--paper); color: var(--ink); }
.stApp::before {
    content: "";
    position: fixed;
    inset: -15%;
    z-index: 0;
    pointer-events: none;
    background:
        radial-gradient(30% 34% at 4% 4%, var(--amb-1), transparent 70%),
        radial-gradient(28% 32% at 96% 6%, var(--amb-2), transparent 70%),
        radial-gradient(30% 34% at 96% 96%, var(--amb-4), transparent 70%),
        radial-gradient(28% 32% at 4% 96%, var(--amb-3), transparent 70%);
    filter: blur(40px);
    opacity: 0.28;
    animation: aa-drift 38s ease-in-out infinite alternate;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stBottom"] > div {
    background: transparent !important;
    position: relative;
    z-index: 1;
}
[data-testid="stHeader"] {
    background: transparent !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
    box-shadow: none !important;
}
[data-testid="stToolbar"] { opacity: 0.55; }
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 1120px;
    padding-top: 3.5rem;
    padding-bottom: 8rem;
}
p, li, label, span { color: var(--ink); }
hr { border-color: rgba(255, 255, 255, 0.6); margin: 2rem 0; }

/* ---------- Type ---------- */
.stApp .aa-wordmark {
    font-family: var(--font-display) !important;
    font-size: clamp(2.75rem, 6vw, 4rem);
    font-weight: 700;
    letter-spacing: -0.035em;
    line-height: 1.02;
    margin: 0;
    color: var(--ink);
}
.stApp .aa-lead {
    font-family: var(--font-display) !important;
    font-size: clamp(1.15rem, 2.2vw, 1.45rem) !important;
    font-weight: 500;
    line-height: 1.35;
    letter-spacing: -0.01em;
    color: var(--ink-2);
    max-width: 30em;
    margin: 0.85rem 0 0;
}
.stApp .aa-wordmark-small {
    font-family: var(--font-display) !important;
    font-size: 1.3rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 2.2rem;
}
.stApp .aa-headline {
    font-family: var(--font-display) !important;
    font-size: clamp(2.1rem, 4.6vw, 3.25rem);
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.06;
    margin: 0.5rem 0 0.75rem;
    max-width: 30ch;
    animation: aa-rise 0.7s var(--ease-out) both;
}
.aa-details { margin: 0 0 1.5rem; animation: aa-rise 0.7s 80ms var(--ease-out) both; }
.stApp .aa-details p { color: var(--ink-2); font-size: 1.05rem; line-height: 1.5; margin: 0.1rem 0; max-width: 70ch; }
.stApp .aa-section-title {
    font-family: var(--font-display) !important;
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 2.5rem 0 0.1rem;
    padding: 0 !important;
}
.stApp .aa-section-count { color: var(--ink-3); font-size: 0.95rem; margin: 0 0 1rem; }
.stApp .aa-privacy {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    color: var(--ink-2);
    font-size: 0.9rem !important;
    margin: 1.2rem 0 0;
    padding: 0.4rem 0.85rem;
    border-radius: 980px;
    background: var(--glass);
    backdrop-filter: var(--glass-blur);
    -webkit-backdrop-filter: var(--glass-blur);
    box-shadow: var(--glass-inset);
}
.aa-privacy svg { flex: none; }
div[data-testid="stCaptionContainer"] p { color: var(--ink-2); font-size: 0.92rem; }

/* ---------- Glass panels: upload panel, export bar, popovers ---------- */
.st-key-upload_panel,
.st-key-export_bar,
[data-testid="stPopoverBody"] {
    background: var(--glass) !important;
    backdrop-filter: var(--glass-blur);
    -webkit-backdrop-filter: var(--glass-blur);
    box-shadow: var(--glass-shadow), var(--glass-inset);
    border: none !important;
}
/* The rim: a thin gradient edge, brightest at the top left where the light hits. */
.st-key-upload_panel::before,
.st-key-export_bar::before {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: inherit;
    padding: 1px;
    background: linear-gradient(140deg, rgba(255, 255, 255, 0.95), rgba(255, 255, 255, 0.2) 38%,
        rgba(255, 255, 255, 0.05) 62%, rgba(255, 255, 255, 0.7));
    -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
    -webkit-mask-composite: xor;
    mask-composite: exclude;
    pointer-events: none;
}
/* The specular sheen across the top of the glass. */
.st-key-upload_panel::after,
.st-key-export_bar::after {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: inherit;
    background: linear-gradient(160deg, rgba(255, 255, 255, 0.5) 0%, rgba(255, 255, 255, 0) 30%);
    pointer-events: none;
}
.st-key-upload_panel > *, .st-key-export_bar > * { position: relative; z-index: 1; }
[data-testid="stPopoverBody"] { border-radius: 18px !important; }

/* ---------- Masthead: centered hero on the upload screen ---------- */
.st-key-masthead {
    margin: 1.5rem auto 2.5rem;
    text-align: center;
    animation: aa-rise 0.8s var(--ease-out) both;
}
.st-key-masthead [data-testid="stMarkdownContainer"] { display: flex; flex-direction: column; align-items: center; }
.aa-app-icon {
    width: 76px;
    height: 76px;
    margin: 0 auto 1.35rem;
    filter: drop-shadow(0 14px 26px rgba(70, 60, 200, 0.28)) drop-shadow(0 2px 4px rgba(30, 30, 80, 0.12));
    animation: aa-pop 0.8s 0.1s var(--ease-spring) both;
}
.aa-app-icon svg { display: block; width: 100%; height: 100%; }
.st-key-masthead .aa-wordmark {
    background: linear-gradient(180deg, #1d1d1f 30%, #4a4a55);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}
.st-key-masthead .aa-lead { margin-left: auto; margin-right: auto; max-width: 44em; text-wrap: balance; }
.st-key-upload_panel { max-width: 760px; margin-left: auto !important; margin-right: auto !important; }

/* ---------- Masthead: glass navigation bar on the results screen ---------- */
.st-key-masthead_compact {
    position: relative;
    margin-bottom: 1.5rem;
    padding: 0.55rem 0.6rem 0.55rem 1rem;
    border-radius: 980px;
    background: rgba(255, 255, 255, 0.72);
    backdrop-filter: var(--glass-blur);
    -webkit-backdrop-filter: var(--glass-blur);
    box-shadow: 0 8px 28px rgba(30, 40, 80, 0.08), var(--glass-inset);
}
.aa-nav-brand { display: flex; align-items: center; gap: 0.6rem; margin: 0; }
.aa-nav-brand svg { width: 30px; height: 30px; flex: none; filter: drop-shadow(0 3px 6px rgba(70, 60, 200, 0.25)); }
.st-key-masthead_compact [data-testid="stButton"] > button { min-height: 2.3rem; }

/* ---------- Results toolbar ---------- */
.st-key-results_head { margin-top: 0.5rem; }
.st-key-toolbar { margin: 0.25rem 0 0.35rem; }
.st-key-toolbar [data-testid="stColumn"]:last-child [data-testid="stButtonGroup"],
.st-key-toolbar [data-testid="stColumn"]:last-child [data-testid="stButtonGroup"] > div { justify-content: flex-end; display: flex; }

/* ---------- Upload panel ---------- */
.st-key-upload_panel {
    position: relative;
    border-radius: 28px;
    padding: 1.4rem 1.4rem 1.2rem;
}
[data-testid="stFileUploader"] > label { display: none; }
[data-testid="stFileUploaderDropzone"] {
    background: rgba(255, 255, 255, 0.6) !important;
    border: 1.5px dashed rgba(60, 60, 90, 0.2) !important;
    border-radius: 20px !important;
    min-height: 11rem !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.6rem;
    text-align: center;
    cursor: pointer;
    box-shadow: inset 0 2px 12px rgba(30, 40, 80, 0.06);
    transition: background 0.3s var(--ease-out), border-color 0.3s var(--ease-out), transform 0.4s var(--ease-spring);
}
[data-testid="stFileUploaderDropzone"]:hover {
    background: rgba(255, 255, 255, 0.55) !important;
    border-color: var(--accent) !important;
}
[data-testid="stFileUploaderDropzone"]:active { transform: scale(0.99); }
[data-testid="stFileUploaderDropzone"]::before {
    content: "Drop photos here";
    font-family: var(--font-display);
    font-size: 1.3rem;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: var(--ink);
}
[data-testid="stFileUploaderDropzone"] > span { order: 2; }
[data-testid="stFileUploaderDropzoneInstructions"] { order: 3; }
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small { color: var(--ink-3); font-size: 0.82rem; }
[data-testid="stFileChip"] {
    background: var(--glass) !important;
    backdrop-filter: var(--glass-blur);
    -webkit-backdrop-filter: var(--glass-blur);
    border: none !important;
    box-shadow: var(--glass-inset);
    border-radius: 14px !important;
    animation: aa-pop 0.45s var(--ease-spring) both;
}
[data-testid="stFileChip"] > div:first-child { border-radius: 9px !important; background-color: rgba(255, 255, 255, 0.5) !important; }

/* ---------- Buttons: clear glass; primary is blue-tinted glass ---------- */
[data-testid="stButton"] > button,
[data-testid="stDownloadButton"] > button,
[data-testid="stPopoverButton"],
[data-testid="stBaseButton-secondary"] {
    border-radius: 980px;
    border: none;
    background: var(--glass);
    backdrop-filter: var(--glass-blur);
    -webkit-backdrop-filter: var(--glass-blur);
    color: var(--ink);
    font-weight: 500;
    font-size: 0.95rem;
    min-height: 2.6rem;
    padding: 0 1.25rem;
    box-shadow: 0 4px 14px rgba(30, 40, 80, 0.08), var(--glass-inset);
    transition: background 0.25s var(--ease-out), transform 0.35s var(--ease-spring), box-shadow 0.25s var(--ease-out);
}
[data-testid="stButton"] > button:hover,
[data-testid="stDownloadButton"] > button:hover,
[data-testid="stPopoverButton"]:hover,
[data-testid="stBaseButton-secondary"]:hover {
    background: var(--glass-hover);
    color: var(--ink);
    transform: translateY(-1px);
    box-shadow: 0 8px 22px rgba(30, 40, 80, 0.12), var(--glass-inset);
}
[data-testid="stButton"] > button:active,
[data-testid="stDownloadButton"] > button:active,
[data-testid="stPopoverButton"]:active,
[data-testid="stBaseButton-secondary"]:active { transform: scale(0.95); }
[data-testid="stButton"] > button[kind="primary"],
[data-testid="stDownloadButton"] > button[kind="primary"] {
    background: linear-gradient(180deg, rgba(38, 140, 255, 0.92), rgba(0, 105, 222, 0.92));
    color: #ffffff;
    box-shadow: 0 8px 22px rgba(0, 113, 227, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.55),
        inset 0 -1px 1px rgba(0, 40, 120, 0.25);
}
[data-testid="stButton"] > button[kind="primary"] p,
[data-testid="stDownloadButton"] > button[kind="primary"] p { color: #ffffff; font-weight: 600; }
[data-testid="stButton"] > button[kind="primary"]:hover,
[data-testid="stDownloadButton"] > button[kind="primary"]:hover {
    background: linear-gradient(180deg, rgba(56, 152, 255, 0.95), rgba(10, 116, 235, 0.95));
    box-shadow: 0 12px 28px rgba(0, 113, 227, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.6),
        inset 0 -1px 1px rgba(0, 40, 120, 0.25);
}
[data-testid="stButton"] > button:disabled { opacity: 0.5; transform: none; }
[data-testid="stButton"] > button[kind="primary"]:disabled {
    background: rgba(255, 255, 255, 0.35);
    box-shadow: var(--glass-inset);
    opacity: 1;
}
[data-testid="stButton"] > button[kind="primary"]:disabled p { color: var(--ink-3); }
button:focus-visible, input:focus-visible, [role="tab"]:focus-visible {
    outline: none !important;
    box-shadow: 0 0 0 4px var(--accent-ring) !important;
}

/* ---------- Pills and segmented control ---------- */
[data-testid="stButtonGroup"] button {
    border-radius: 980px !important;
    border: none !important;
    background: var(--glass) !important;
    backdrop-filter: var(--glass-blur);
    -webkit-backdrop-filter: var(--glass-blur);
    box-shadow: 0 3px 10px rgba(30, 40, 80, 0.06), var(--glass-inset);
    color: var(--ink) !important;
    font-weight: 500;
    transition: background 0.3s var(--ease-out), color 0.3s var(--ease-out), transform 0.35s var(--ease-spring),
        box-shadow 0.3s var(--ease-out);
}
[data-testid="stButtonGroup"] button:hover { background: var(--glass-hover) !important; transform: translateY(-1px); }
[data-testid="stButtonGroup"] button:active { transform: scale(0.94); }
[data-testid="stButtonGroup"] button[kind$="Active"],
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[aria-pressed="true"] {
    background: rgba(29, 29, 31, 0.84) !important;
    color: #ffffff !important;
    box-shadow: 0 6px 18px rgba(20, 20, 30, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.28) !important;
}
[data-testid="stButtonGroup"] button[kind$="Active"] p,
[data-testid="stButtonGroup"] button[aria-checked="true"] p,
[data-testid="stButtonGroup"] button[aria-pressed="true"] p { color: #ffffff !important; }

/* ---------- Inputs ---------- */
[data-testid="stTextInput"] input {
    background: transparent !important;
    border-radius: 14px !important;
    font-size: 1rem;
}
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextInput"] [data-baseweb="base-input"] {
    border: none !important;
    border-radius: 14px !important;
    background: var(--glass) !important;
    backdrop-filter: var(--glass-blur);
    -webkit-backdrop-filter: var(--glass-blur);
    box-shadow: var(--glass-inset);
    transition: box-shadow 0.25s var(--ease-out), background 0.25s var(--ease-out);
}
[data-testid="stTextInput"] [data-baseweb="base-input"] { box-shadow: none; backdrop-filter: none; background: transparent !important; }
[data-testid="stTextInput"] [data-baseweb="input"]:focus-within {
    background: var(--glass-hover) !important;
    box-shadow: 0 0 0 4px var(--accent-ring), var(--glass-inset);
}
.st-key-search_box [data-testid="stTextInput"] input {
    padding-left: 2.4rem;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%237c7c84' stroke-width='2.4' stroke-linecap='round'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='m20 20-3.5-3.5'/%3E%3C/svg%3E") !important;
    background-repeat: no-repeat !important;
    background-position: 0.9rem center !important;
}

/* ---------- Expanders: a glass sheet ---------- */
[data-testid="stExpander"] details {
    border: none;
    border-radius: 20px;
    background: var(--glass);
    backdrop-filter: var(--glass-blur);
    -webkit-backdrop-filter: var(--glass-blur);
    box-shadow: var(--glass-shadow), var(--glass-inset);
}
[data-testid="stExpander"] summary p { font-weight: 600; font-size: 1.02rem; }
[data-testid="stExpanderDetails"] { animation: aa-rise 0.45s var(--ease-out) both; }

/* ---------- Progress ---------- */
[data-testid="stProgress"] { margin-top: 1.5rem; }
[data-testid="stProgress"] [data-testid="stMarkdownContainer"] p {
    font-size: 1rem !important;
    font-weight: 600;
    color: var(--ink);
    margin: 0 0 0.6rem;
    line-height: 1.4;
}
[data-testid="stProgress"] [data-baseweb="progress-bar"] > div {
    height: 8px !important;
    border-radius: 8px;
    background: #e6e7ec !important;
    box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.06);
}
[data-testid="stProgress"] [data-baseweb="progress-bar"] > div > div > div {
    background: linear-gradient(90deg, #38a0ff, var(--accent)) !important;
    border-radius: 8px;
    transition: width 0.6s var(--ease-out);
}

/* ---------- Photo grid ---------- */
.aa-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(168px, 1fr));
    gap: 22px 16px;
    margin: 0.5rem 0 0.5rem;
}
.aa-tile { margin: 0; min-width: 0; cursor: zoom-in; outline: none; animation: aa-tile-in 0.6s var(--delay, 0ms) var(--ease-out) both; }
.aa-tile-media {
    position: relative;
    aspect-ratio: 1 / 1;
    border-radius: 18px;
    overflow: hidden;
    background: var(--glass);
    box-shadow: 0 10px 26px rgba(30, 40, 80, 0.14), 0 1px 3px rgba(30, 40, 80, 0.08);
    transition: transform 0.5s var(--ease-spring), box-shadow 0.5s var(--ease-out);
}
/* A glass rim over each photo. */
.aa-tile-media::after {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: inherit;
    box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.6);
    background: linear-gradient(155deg, rgba(255, 255, 255, 0.22) 0%, rgba(255, 255, 255, 0) 28%);
    pointer-events: none;
}
.aa-tile-media img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform 0.7s var(--ease-out);
}
.aa-tile:hover .aa-tile-media { transform: translateY(-3px); box-shadow: 0 18px 36px rgba(30, 40, 80, 0.2), 0 2px 6px rgba(30, 40, 80, 0.08); }
.aa-tile:hover .aa-tile-media img { transform: scale(1.05); }
.aa-tile:active .aa-tile-media { transform: scale(0.97); }
.aa-tile:focus-visible .aa-tile-media { box-shadow: 0 0 0 4px var(--accent-ring), 0 10px 26px rgba(30, 40, 80, 0.14); }

/* ---------- Photo viewer dialog ---------- */
div[role="dialog"]:has(.aa-viewer-facts) {
    border-radius: 28px !important;
    background: rgba(255, 255, 255, 0.86) !important;
    backdrop-filter: var(--glass-blur);
    -webkit-backdrop-filter: var(--glass-blur);
    box-shadow: 0 40px 100px rgba(20, 30, 60, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.9) !important;
    border: none !important;
    animation: aa-viewer-in 0.5s var(--ease-spring) both;
}
div[role="dialog"]:has(.aa-viewer-facts) [data-testid="stImage"] img {
    border-radius: 18px;
    max-height: 62vh;
    object-fit: contain;
    background: #f4f5f8;
}
.aa-viewer-facts {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 0.75rem 1.5rem;
    margin: 0.75rem 0 0;
}
.aa-viewer-facts div { min-width: 0; }
.aa-viewer-facts dt { font-size: 0.8rem; color: var(--ink-3); margin: 0 0 0.15rem; }
.aa-viewer-facts dd { margin: 0; font-size: 1rem; font-weight: 600; color: var(--ink); overflow-wrap: anywhere; }
@keyframes aa-viewer-in {
    from { opacity: 0; transform: translateY(18px) scale(0.96); }
    to { opacity: 1; transform: none; }
}
.aa-tile-missing { display: grid; place-items: center; height: 100%; color: var(--ink-3); font-size: 0.85rem; }
.aa-tile figcaption { padding: 0.6rem 0.15rem 0; display: flex; flex-direction: column; gap: 0.1rem; min-width: 0; }
.aa-tile-name {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--ink);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.aa-tile-was, .aa-tile-album {
    font-size: 0.78rem;
    color: var(--ink-3);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.aa-tile-album { color: var(--accent); }
.aa-empty { color: var(--ink-2); font-size: 1rem; padding: 2.5rem 0; }

/* ---------- Export bar: a floating glass capsule ---------- */
.st-key-export_bar {
    position: fixed;
    left: 50%;
    bottom: 1.25rem;
    transform: translateX(-50%);
    width: min(780px, calc(100vw - 2rem));
    z-index: 999;
    border-radius: 26px;
    background: rgba(255, 255, 255, 0.72) !important;
    box-shadow: 0 22px 60px rgba(30, 40, 80, 0.18), 0 2px 8px rgba(30, 40, 80, 0.06), var(--glass-inset);
    padding: 0.7rem 0.8rem 0.7rem 1.35rem;
    animation: aa-bar-in 0.9s 0.25s var(--ease-spring) both;
}
.st-key-export_bar [data-testid="stHorizontalBlock"] { align-items: center; }
.st-key-export_bar [data-testid="stColumn"] { display: flex; flex-direction: column; justify-content: center; }
.st-key-export_bar [data-testid="stMarkdown"], .st-key-export_bar [data-testid="stMarkdownContainer"] { margin: 0 !important; padding: 0 !important; }
.st-key-export_bar [data-testid="stMarkdownContainer"] > :last-child { margin-bottom: 0 !important; }
.aa-export-count { font-weight: 600; font-size: 0.98rem; margin: 0; line-height: 1.25; }
.aa-export-hint { color: var(--ink-2); font-size: 0.82rem; margin: 0; line-height: 1.3; }

/* Browsers without backdrop blur get more solid glass so text stays readable. */
@supports not ((backdrop-filter: blur(1px)) or (-webkit-backdrop-filter: blur(1px))) {
    :root { --glass: rgba(255, 255, 255, 0.82); --glass-hover: rgba(255, 255, 255, 0.92); }
    .st-key-export_bar { background: rgba(255, 255, 255, 0.94) !important; }
}

/* ---------- Motion ---------- */
@keyframes aa-drift {
    0% { transform: translate3d(0, 0, 0) rotate(0deg) scale(1); }
    50% { transform: translate3d(3%, -2%, 0) rotate(6deg) scale(1.05); }
    100% { transform: translate3d(-2%, 3%, 0) rotate(-4deg) scale(1.02); }
}
@keyframes aa-rise {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: none; }
}
@keyframes aa-tile-in {
    from { opacity: 0; transform: translateY(16px) scale(0.96); filter: blur(6px); }
    to { opacity: 1; transform: none; filter: blur(0); }
}
@keyframes aa-pop {
    from { opacity: 0; transform: scale(0.9); }
    to { opacity: 1; transform: none; }
}
@keyframes aa-bar-in {
    from { opacity: 0; transform: translate(-50%, 28px) scale(0.94); filter: blur(8px); }
    to { opacity: 1; transform: translateX(-50%); filter: blur(0); }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-delay: 0ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }
}

/* ---------- Small screens ---------- */
@media (max-width: 640px) {
    .block-container, [data-testid="stMainBlockContainer"] { padding-top: 2.25rem; }
    .aa-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px 10px; }
    .st-key-upload_panel { padding: 1rem; border-radius: 22px; }
    /* Masthead: wordmark on its own line, the two buttons side by side below it.
       Export bar: the two buttons side by side. Streamlit would otherwise stack every column. */
    .st-key-masthead_compact [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 0.5rem !important; }
    .st-key-export_bar [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 0.5rem !important; }
    .st-key-masthead_compact [data-testid="stColumn"],
    .st-key-export_bar [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; flex: 1 1 0 !important; }
    .st-key-masthead_compact [data-testid="stColumn"]:first-child { flex: 1 1 100% !important; }
    .st-key-masthead_compact { border-radius: 24px; padding: 0.6rem; }
    .st-key-toolbar [data-testid="stHorizontalBlock"] { gap: 0.6rem !important; }
    .st-key-masthead_compact [data-testid="stButton"] > button p { white-space: nowrap; }
    .st-key-export_bar { bottom: 0.6rem; border-radius: 22px; padding: 0.55rem; }
    .st-key-export_bar [data-testid="stColumn"]:first-child { display: none; }
}
</style>
"""

# The app's icon: two stacked photos on a blue-violet tile.
APP_ICON = (
    '<svg viewBox="0 0 80 80" aria-hidden="true"><defs>'
    '<linearGradient id="aaIconBg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#3a8dff"/>'
    '<stop offset="1" stop-color="#8b5cf6"/></linearGradient>'
    '<linearGradient id="aaIconSky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffd6a5"/>'
    '<stop offset="1" stop-color="#ff9f8a"/></linearGradient></defs>'
    '<rect width="80" height="80" rx="20" fill="url(#aaIconBg)"/>'
    '<rect x="17" y="15" width="40" height="34" rx="6" fill="#ffffff" opacity="0.45" transform="rotate(-8 37 32)"/>'
    '<rect x="22" y="26" width="40" height="34" rx="6" fill="#ffffff"/>'
    '<rect x="26" y="30" width="32" height="22" rx="3" fill="url(#aaIconSky)"/>'
    '<circle cx="51" cy="36" r="3.2" fill="#ffffff"/>'
    '<path d="M26 52 L36 40 L44 48 L49 43 L58 52 Z" fill="#5b6bd6"/>'
    "</svg>"
)

LOCK_ICON = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="4" y="11" width="16" height="10" rx="2.5"/>'
    '<path d="M8 11V7.5a4 4 0 0 1 8 0V11"/></svg>'
)


def apply_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def apply_ambient(colors: Sequence[str]) -> None:
    """Tint the backdrop with up to four colors (for example, taken from the user's photos)."""
    if not colors:
        return
    palette = list(colors)
    while len(palette) < 4:
        palette.append(palette[len(palette) % len(colors)])
    rules = "".join(f"--amb-{index + 1}: {color};" for index, color in enumerate(palette[:4]))
    st.markdown(f"<style>:root {{ {rules} }}</style>", unsafe_allow_html=True)
