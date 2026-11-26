"""Shared Streamlit presentation helpers (neon magenta "liquid glass" theme).

Keeps the design system and the reusable blocks (hero, notices, answer cards,
chart theming, service cards) out of the page scripts so every page looks
identical without duplicating markup.

Only presentation lives here - no retrieval logic, no data access. Component
class names are stable; page scripts only call the helpers.
"""

from __future__ import annotations

import html
from string import Template
from typing import Any, Callable, Mapping, Sequence

import streamlit as st

from utils.config import (
    settings,
    COLOR_ACCENT,
    COLOR_BACKGROUND,
    COLOR_BORDER,
    COLOR_DANGER,
    COLOR_SUCCESS,
    COLOR_TEXT,
    COLOR_TEXT_MUTED,
    COLOR_WARNING,
)

# ---------------------------------------------------------------------------
# Design tokens + stylesheet
# ---------------------------------------------------------------------------

_CSS_TEMPLATE = Template(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

  :root {
    --bg: $background;
    --bg-soft: #0D0A14;
    --card: #17111F;
    --elevated: #21172B;
    --glass: rgba(23, 17, 31, 0.72);
    --glass-strong: rgba(33, 23, 43, 0.78);
    --magenta: #F02BDB;
    --pink: #D946EF;
    --violet: #8B5CF6;
    --lavender: #C084FC;
    --accent: $accent;
    --text: $text;
    --text-2: #B8AFC4;
    --muted: $muted;
    --success: $success;
    --warning: $warning;
    --danger: $danger;
    --border: rgba(255, 255, 255, 0.09);
    --border-soft: rgba(255, 255, 255, 0.06);
    --border-strong: rgba(255, 255, 255, 0.16);
    --border-magenta: rgba(240, 43, 219, 0.28);
    --border-violet: rgba(139, 92, 246, 0.22);
    --glow-magenta: rgba(240, 43, 219, 0.30);
    --glow-pink: rgba(217, 70, 239, 0.22);
    --glow-violet: rgba(139, 92, 246, 0.22);
    --radius: 18px;
    --radius-lg: 24px;
    --shadow: 0 18px 44px -24px rgba(0, 0, 0, 0.85), inset 0 1px 0 rgba(255, 255, 255, 0.07);
    --shadow-lg: 0 30px 80px -34px rgba(0, 0, 0, 0.92), inset 0 1px 0 rgba(255, 255, 255, 0.09);
    --blur: blur(26px) saturate(150%);
    --ease: cubic-bezier(.22, .61, .36, 1);
  }

  /* ---------------------------------------------------------------- base -- */
  html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--bg);
    color: var(--text);
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
  }
  .stApp {
    background-image:
      radial-gradient(ellipse 780px 540px at 10% -6%, rgba(240, 43, 219, 0.30), transparent 62%),
      radial-gradient(ellipse 820px 560px at 94% 2%, rgba(139, 92, 246, 0.22), transparent 60%),
      radial-gradient(ellipse 900px 620px at 82% 84%, rgba(217, 70, 239, 0.12), transparent 62%),
      radial-gradient(ellipse 680px 460px at 18% 74%, rgba(192, 132, 252, 0.08), transparent 60%),
      linear-gradient(180deg, #0A0810 0%, #08070D 46%, #09060F 100%);
    background-attachment: fixed;
  }
  [data-testid="stHeader"], [data-testid="stToolbar"] { background: transparent; }
  .block-container {
    padding-top: 2.1rem;
    padding-bottom: 4.5rem;
    max-width: 1240px;
  }
  @media (max-width: 700px) {
    .block-container { padding-left: .9rem; padding-right: .9rem; padding-top: 1.1rem; }
  }

  h1, h2, h3, h4, h5 {
    font-family: "Manrope", "Inter", sans-serif;
    color: var(--text);
    letter-spacing: -0.025em;
  }
  h1 { font-weight: 800; }
  h2 { font-size: 1.4rem; font-weight: 700; margin-top: 2rem; }
  h4 { font-size: 1.02rem; font-weight: 700; }
  p, li, label, span { color: var(--text-2); }
  a { color: var(--lavender); text-decoration: none; }
  a:hover { color: var(--magenta); }
  strong { color: var(--text); }
  hr { border-color: var(--border-soft); }
  [data-testid="stCaptionContainer"] p, .stCaption, small {
    color: var(--muted) !important;
    font-size: 0.78rem;
    line-height: 1.5;
  }
  ::selection { background: rgba(240, 43, 219, 0.38); color: #fff; }
  ::-webkit-scrollbar { width: 10px; height: 10px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb {
    background: rgba(255, 255, 255, 0.12);
    border-radius: 999px;
    border: 2px solid transparent;
    background-clip: content-box;
  }
  ::-webkit-scrollbar-thumb:hover { background: rgba(240, 43, 219, 0.45); background-clip: content-box; }

  /* Section headings inside the page get a neon magenta rule. */
  .block-container h3 {
    position: relative;
    padding-left: 0.85rem;
    font-size: 1.06rem;
    font-weight: 700;
    margin: 1.9rem 0 0.75rem;
  }
  .block-container h3::before {
    content: "";
    position: absolute;
    left: 0;
    top: 0.32em;
    width: 3px;
    height: 1em;
    border-radius: 3px;
    background: linear-gradient(180deg, var(--magenta), var(--violet));
    box-shadow: 0 0 14px var(--glow-magenta);
  }

  /* ------------------------------------------------------------- sidebar -- */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(13, 10, 20, 0.96) 0%, rgba(10, 8, 16, 0.985) 100%);
    border-right: 1px solid var(--border-soft);
    box-shadow: 24px 0 60px rgba(0, 0, 0, 0.45);
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
  }
  [data-testid="stSidebar"] > div:first-child { padding-top: 0.9rem; }
  [data-testid="stSidebar"] hr { border-color: var(--border-soft); margin: 1.1rem 0; }
  [data-testid="stSidebar"] h3 {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: var(--muted);
    margin: 0.9rem 0 0.6rem;
    font-weight: 700;
    font-family: "Inter", sans-serif;
  }
  [data-testid="stSidebar"] p,
  [data-testid="stSidebar"] li { font-size: 0.82rem; }

  /* Small link back to the public landing page. */
  [data-testid="stSidebar"] .campus-back {
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    color: var(--muted);
    transition: color .18s var(--ease);
  }
  [data-testid="stSidebar"] .campus-back:hover { color: var(--magenta); }

  /* Brand line above the page navigation. */
  [data-testid="stSidebarNav"]::before {
    content: "Campus Service Chatbot";
    display: block;
    font-family: "Manrope", sans-serif;
    font-weight: 700;
    font-size: 0.88rem;
    line-height: 1.3;
    letter-spacing: -0.02em;
    color: var(--text);
    padding: 0.35rem 1.05rem 0.9rem;
    background: radial-gradient(240px 70px at 18% 100%, rgba(240, 43, 219, 0.22), transparent 70%);
  }
  [data-testid="stSidebarNav"] ul { padding: 0 0.6rem; gap: 0.18rem; }
  [data-testid="stSidebarNav"] li { margin: 0; }
  [data-testid="stSidebarNav"] a {
    border-radius: 12px;
    padding: 0.5rem 0.7rem;
    color: var(--text-2);
    font-size: 0.84rem;
    font-weight: 500;
    border: 1px solid transparent;
    transition: background .18s var(--ease), color .18s var(--ease), border-color .18s var(--ease);
  }
  [data-testid="stSidebarNav"] a:hover {
    background: var(--glass);
    color: var(--text);
    border-color: var(--border-soft);
  }
  [data-testid="stSidebarNav"] a[aria-current="page"] {
    background: linear-gradient(135deg, rgba(240, 43, 219, 0.36), rgba(139, 92, 246, 0.24));
    border-color: rgba(240, 43, 219, 0.45);
    color: #FFFFFF;
    font-weight: 600;
    box-shadow: 0 0 26px var(--glow-magenta), inset 0 1px 0 rgba(255, 255, 255, 0.14);
  }
  [data-testid="stSidebarNav"] a[aria-current="page"] span { color: #FFFFFF; }
  [data-testid="stSidebarNav"] a span {
    white-space: normal;
    overflow: visible;
    text-overflow: clip;
    line-height: 1.3;
  }
  [data-testid="stSidebarNavSeparator"] { border-color: var(--border-soft); }

  /* The entry script is app.py, so Streamlit labels it "app"; present it as
     "Chat" without touching routing or the run command. */
  [data-testid="stSidebarNav"] li:first-child a span { display: none; }
  [data-testid="stSidebarNav"] li:first-child a::after {
    content: "Chat";
    font-size: 0.85rem;
    font-weight: inherit;
    color: inherit;
  }

  /* --------------------------------------------------------- hero panel -- */
  .campus-hero {
    position: relative;
    overflow: hidden;
    padding: 2.1rem 2.2rem 1.9rem;
    border-radius: 26px;
    border: 1px solid var(--border);
    background:
      radial-gradient(120% 160% at 12% -20%, rgba(240, 43, 219, 0.20), transparent 55%),
      linear-gradient(150deg, rgba(255, 255, 255, 0.07) 0%, rgba(23, 17, 31, 0.55) 48%, rgba(139, 92, 246, 0.14) 100%);
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    box-shadow: var(--shadow-lg);
    margin-bottom: 1.25rem;
    animation: glass-in .5s var(--ease) both;
  }
  .campus-hero::before {
    content: "";
    position: absolute;
    width: 520px;
    height: 520px;
    right: -170px;
    top: -290px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(240, 43, 219, 0.40), rgba(139, 92, 246, 0.12) 55%, transparent 72%);
    filter: blur(8px);
    pointer-events: none;
  }
  .campus-hero::after {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: inherit;
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.05), transparent 42%);
    pointer-events: none;
  }
  /* Horizontal light bar + soft cone, echoing the reference's top spotlight. */
  .campus-spotlight {
    position: absolute;
    top: 0;
    left: 22%;
    width: 56%;
    height: 2px;
    border-radius: 999px;
    background: linear-gradient(90deg, transparent, var(--magenta) 18%, var(--pink) 50%, var(--violet) 82%, transparent);
    box-shadow: 0 0 34px 5px var(--glow-magenta);
    pointer-events: none;
  }
  .campus-spotlight::after {
    content: "";
    position: absolute;
    top: 0;
    left: -22%;
    width: 144%;
    height: 210px;
    background: radial-gradient(ellipse 60% 100% at 50% 0%, rgba(240, 43, 219, 0.24), rgba(139, 92, 246, 0.08) 52%, transparent 76%);
    filter: blur(14px);
    pointer-events: none;
  }
  .campus-eyebrow {
    position: relative;
    z-index: 1;
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #F2A9EA;
    margin-bottom: 0.85rem;
  }
  .campus-eyebrow::before {
    content: "";
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--magenta);
    box-shadow: 0 0 14px var(--magenta);
  }
  .campus-hero h1 {
    position: relative;
    z-index: 1;
    margin: 0 0 0.55rem;
    font-size: clamp(2rem, 3.6vw, 2.95rem);
    line-height: 1.08;
    font-weight: 800;
    letter-spacing: -0.042em;
    color: var(--text);
  }
  .campus-hero p.campus-sub {
    position: relative;
    z-index: 1;
    margin: 0;
    max-width: 64ch;
    color: var(--text-2);
    font-size: 0.98rem;
    line-height: 1.65;
  }
  .campus-chips {
    position: relative;
    z-index: 1;
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 1.3rem;
  }
  .campus-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.11);
    color: #F3EDF9;
    padding: 0.34rem 0.75rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 500;
    letter-spacing: 0.01em;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
  }
  .campus-chip::before {
    content: "";
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: var(--magenta);
    box-shadow: 0 0 8px var(--magenta);
  }

  /* ------------------------------------------------------------- notice -- */
  .campus-notice {
    display: flex;
    gap: 0.7rem;
    align-items: flex-start;
    background: linear-gradient(135deg, rgba(139, 92, 246, 0.16), rgba(23, 17, 31, 0.55));
    border: 1px solid var(--border-violet);
    border-radius: 16px;
    padding: 0.85rem 1rem;
    color: #DCCBF5;
    font-size: 0.82rem;
    line-height: 1.55;
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    margin: 0 0 1.35rem;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
  }
  .campus-notice svg { flex: 0 0 auto; margin-top: 2px; }
  .campus-notice strong { color: #F1E4FF; }

  /* -------------------------------------------------- answer + fallback -- */
  .campus-answer {
    position: relative;
    background: linear-gradient(160deg, rgba(255, 255, 255, 0.055), rgba(23, 17, 31, 0.55));
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.05rem 1.15rem 1.05rem 1.25rem;
    color: var(--text);
    font-size: 0.95rem;
    line-height: 1.65;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
  }
  .campus-answer::before {
    content: "";
    position: absolute;
    left: 0;
    top: 14px;
    bottom: 14px;
    width: 3px;
    border-radius: 3px;
    background: linear-gradient(180deg, var(--magenta), var(--violet));
    box-shadow: 0 0 16px var(--glow-magenta);
  }
  .campus-answer p { margin: 0 0 0.55rem; color: #EDE6F3; }
  .campus-answer p:last-child { margin-bottom: 0; }

  .campus-fallback {
    background: linear-gradient(150deg, rgba(240, 43, 219, 0.16), rgba(33, 23, 43, 0.62));
    border: 1px solid var(--border-magenta);
    border-radius: var(--radius);
    padding: 1rem 1.1rem;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
  }
  .campus-fallback h4 {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin: 0 0 0.45rem;
    color: #FFA8F4;
    font-size: 0.95rem;
    font-weight: 700;
  }
  .campus-fallback p { margin: 0; color: #E6D8F2; font-size: 0.92rem; line-height: 1.55; }
  .campus-fallback .campus-meta { color: #B9A6CE; margin-top: 0.55rem; }

  .campus-meta {
    color: var(--muted);
    font-size: 0.75rem;
    margin-top: 0.5rem;
    letter-spacing: 0.01em;
  }
  .campus-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.24rem 0.62rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    border: 1px solid transparent;
  }
  .campus-badge::before {
    content: "";
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: currentColor;
    box-shadow: 0 0 8px currentColor;
  }
  .campus-badge.ok {
    background: rgba(192, 132, 252, 0.14);
    color: #D9BAFF;
    border-color: rgba(192, 132, 252, 0.36);
  }
  .campus-badge.warn {
    background: rgba(217, 70, 239, 0.12);
    color: #FFB0F2;
    border-color: rgba(217, 70, 239, 0.32);
  }
  .campus-footer {
    color: var(--muted);
    font-size: 0.73rem;
    text-align: center;
    margin-top: 2.6rem;
    padding-top: 1.1rem;
    border-top: 1px solid var(--border-soft);
    letter-spacing: 0.02em;
  }

  /* ------------------------------------------------------ section heads -- */
  .campus-section-head { margin: 2.1rem 0 0.9rem; }
  .campus-section-head h3 {
    margin: 0 0 0.3rem;
    padding-left: 0.85rem;
    font-size: 1.12rem;
    font-weight: 700;
    letter-spacing: -0.02em;
  }
  .campus-section-head p {
    margin: 0;
    padding-left: 0.9rem;
    font-size: 0.84rem;
    color: var(--muted);
  }

  /* ------------------------------------------------------ service cards -- */
  .campus-service {
    padding: 0.15rem 0 0.35rem;
  }
  .campus-service-icon {
    width: 46px;
    height: 46px;
    margin-bottom: 0.85rem;
    border-radius: 14px;
    display: grid;
    place-items: center;
    color: var(--magenta);
    background: linear-gradient(140deg, rgba(240, 43, 219, 0.24), rgba(139, 92, 246, 0.16));
    border: 1px solid var(--border-magenta);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.14), 0 0 24px rgba(240, 43, 219, 0.18);
  }
  .campus-service-icon svg { display: block; }
  .campus-service-title {
    font-family: "Manrope", sans-serif;
    font-size: 1rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--text);
  }
  .campus-service-desc {
    margin: 0.35rem 0 0;
    font-size: 0.82rem;
    line-height: 1.55;
    color: var(--text-2);
    min-height: 3.9em;
  }

  [data-testid="stVerticalBlockBorderWrapper"]:has(.campus-service),
  [data-testid="stVerticalBlock"]:has(.campus-service) {
    border: 1px solid var(--border) !important;
    border-radius: 22px !important;
    background:
      radial-gradient(150% 130% at 0% 0%, rgba(240, 43, 219, 0.10), transparent 58%),
      linear-gradient(160deg, rgba(33, 23, 43, 0.74), rgba(23, 17, 31, 0.58)) !important;
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    box-shadow: 0 24px 60px -34px rgba(0, 0, 0, 0.95), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    transition: transform .22s var(--ease), border-color .22s var(--ease), box-shadow .22s var(--ease);
  }
  [data-testid="stVerticalBlockBorderWrapper"]:has(.campus-service):hover,
  [data-testid="stVerticalBlock"]:has(.campus-service):hover {
    transform: translateY(-4px);
    border-color: var(--border-magenta) !important;
    box-shadow: 0 30px 66px -30px var(--glow-magenta), 0 0 0 1px rgba(240, 43, 219, 0.14),
                inset 0 1px 0 rgba(255, 255, 255, 0.10);
  }
  [data-testid="stVerticalBlockBorderWrapper"]:has(.campus-service) .stButton > button,
  [data-testid="stVerticalBlock"]:has(.campus-service) .stButton > button {
    background: rgba(240, 43, 219, 0.10);
    border-color: rgba(240, 43, 219, 0.30);
    color: #F6CFF5;
    font-size: 0.78rem;
    padding: 0.4rem 0.8rem;
  }
  [data-testid="stVerticalBlockBorderWrapper"]:has(.campus-service) .stButton > button:hover,
  [data-testid="stVerticalBlock"]:has(.campus-service) .stButton > button:hover {
    background: linear-gradient(135deg, rgba(240, 43, 219, 0.9), rgba(139, 92, 246, 0.85));
    border-color: transparent;
    color: #FFFFFF;
    box-shadow: 0 10px 26px var(--glow-magenta);
  }
  [data-testid="stVerticalBlockBorderWrapper"]:has(.campus-service) .stButton > button p,
  [data-testid="stVerticalBlock"]:has(.campus-service) .stButton > button p { color: inherit; }

  /* Bordered containers elsewhere (e.g. the algorithm comparison columns). */
  [class*="st-key-algo-card"] {
    border: 1px solid var(--border) !important;
    border-radius: 20px !important;
    background:
      radial-gradient(150% 130% at 0% 0%, rgba(139, 92, 246, 0.10), transparent 58%),
      linear-gradient(160deg, rgba(33, 23, 43, 0.68), rgba(23, 17, 31, 0.55)) !important;
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    box-shadow: var(--shadow);
  }

  /* ------------------------------------------------------------- buttons -- */
  .stButton > button,
  [data-testid="stFormSubmitButton"] > button,
  [data-testid="stDownloadButton"] > button,
  [data-testid="stBaseButton-secondary"],
  [data-testid="stBaseButton-primary"] {
    border-radius: 12px;
    border: 1px solid var(--border);
    background: var(--glass);
    color: var(--text);
    font-family: "Inter", sans-serif;
    font-weight: 600;
    font-size: 0.84rem;
    padding: 0.52rem 0.9rem;
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
    transition: background .18s var(--ease), border-color .18s var(--ease),
                transform .18s var(--ease), box-shadow .18s var(--ease);
  }
  .stButton > button:hover,
  [data-testid="stFormSubmitButton"] > button:hover,
  [data-testid="stDownloadButton"] > button:hover,
  [data-testid="stBaseButton-secondary"]:hover {
    background: var(--glass-strong);
    border-color: var(--border-magenta);
    color: var(--text);
    transform: translateY(-1px);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.42), 0 0 20px rgba(240, 43, 219, 0.16);
  }
  .stButton > button:active { transform: translateY(0); }
  .stButton > button:focus-visible,
  [data-testid="stFormSubmitButton"] > button:focus-visible {
    outline: 2px solid rgba(240, 43, 219, 0.55);
    outline-offset: 2px;
  }
  .stButton > button[kind="primary"] p,
  .stButton > button[kind="primary"] span,
  [data-testid="stFormSubmitButton"] > button[kind="primary"] p,
  [data-testid="stBaseButton-primary"] p { color: #FFFFFF !important; }
  .stButton > button[kind="primary"],
  [data-testid="stFormSubmitButton"] > button[kind="primary"],
  [data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #F02BDB 0%, #D946EF 55%, #8B5CF6 100%);
    border-color: rgba(255, 255, 255, 0.24);
    color: #FFFFFF;
    box-shadow: 0 12px 32px rgba(240, 43, 219, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.32);
  }
  .stButton > button[kind="primary"]:hover,
  [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover,
  [data-testid="stBaseButton-primary"]:hover {
    background: linear-gradient(135deg, #FF45E8 0%, #E85BF6 50%, #A279FF 100%);
    color: #FFFFFF;
    box-shadow: 0 16px 40px rgba(240, 43, 219, 0.44), inset 0 1px 0 rgba(255, 255, 255, 0.40);
  }
  .stButton > button:disabled,
  [data-testid="stFormSubmitButton"] > button:disabled {
    opacity: 0.42;
    transform: none;
    box-shadow: none;
    cursor: not-allowed;
  }

  /* -------------------------------------------------------------- inputs -- */
  [data-testid="stTextInput"] input,
  [data-testid="stTextArea"] textarea,
  [data-testid="stNumberInput"] input,
  [data-baseweb="input"],
  [data-baseweb="textarea"],
  [data-testid="stSelectbox"] [data-baseweb="select"] > div,
  [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    background: rgba(255, 255, 255, 0.045) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text) !important;
    font-family: "Inter", sans-serif;
    font-size: 0.88rem;
    transition: border-color .18s var(--ease), box-shadow .18s var(--ease), background .18s var(--ease);
  }
  [data-testid="stTextInput"] input::placeholder,
  [data-testid="stTextArea"] textarea::placeholder,
  [data-testid="stChatInput"] textarea::placeholder {
    color: #7E7489 !important;
  }
  [data-testid="stTextInput"] > div:focus-within,
  [data-testid="stTextArea"] > div:focus-within,
  [data-testid="stNumberInput"] > div:focus-within,
  [data-baseweb="input"]:focus-within,
  [data-baseweb="textarea"]:focus-within,
  [data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
    border-color: rgba(240, 43, 219, 0.55) !important;
    box-shadow: 0 0 0 3px rgba(240, 43, 219, 0.16) !important;
    background: rgba(255, 255, 255, 0.06) !important;
  }
  [data-testid="stWidgetLabel"] p {
    color: var(--text-2);
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.02em;
  }
  [data-baseweb="popover"] [role="listbox"],
  [data-baseweb="popover"] ul {
    background: #140E1E !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.5);
  }
  [data-baseweb="popover"] li { color: var(--text-2); font-size: 0.85rem; }
  [data-baseweb="popover"] li:hover,
  [data-baseweb="popover"] li[aria-selected="true"] {
    background: rgba(240, 43, 219, 0.18) !important;
    color: #FFF0FC !important;
  }
  [data-baseweb="tag"] {
    background: rgba(240, 43, 219, 0.18) !important;
    border: 1px solid rgba(240, 43, 219, 0.35) !important;
    color: #FFD6F8 !important;
    border-radius: 8px !important;
  }

  /* Slider */
  [data-testid="stSlider"] [role="slider"] {
    background: #F02BDB !important;
    border-color: #F02BDB !important;
    box-shadow: 0 0 0 4px rgba(240, 43, 219, 0.20), 0 2px 10px rgba(0, 0, 0, 0.45) !important;
  }
  [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div { background: var(--accent) !important; }
  [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]:focus {
    box-shadow: 0 0 0 5px rgba(240, 43, 219, 0.28) !important;
  }

  /* Checkbox + radio */
  [data-testid="stCheckbox"] label span,
  [role="radiogroup"] label { color: var(--text-2); font-size: 0.85rem; }
  [role="radiogroup"] label:hover { color: var(--text); }

  /* ----------------------------------------------------------- expander -- */
  [data-testid="stExpander"] details {
    background: var(--glass);
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    overflow: hidden;
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    transition: border-color .18s var(--ease);
  }
  [data-testid="stExpander"] details:hover { border-color: var(--border-magenta) !important; }
  [data-testid="stExpander"] summary { padding: 0.7rem 0.95rem; }
  [data-testid="stExpander"] summary:hover { background: rgba(255, 255, 255, 0.03); }
  [data-testid="stExpander"] summary p { color: var(--text-2); font-weight: 600; font-size: 0.85rem; }
  [data-testid="stExpander"] [data-testid="stExpanderDetails"] { padding: 0.2rem 0.95rem 0.9rem; }

  /* --------------------------------------------------------------- tabs -- */
  [data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 0.35rem;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--border-soft);
    padding: 0.32rem;
    border-radius: 14px;
  }
  [data-testid="stTabs"] button[data-baseweb="tab"] {
    border-radius: 10px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--text-2);
    font-family: "Inter", sans-serif;
    font-weight: 600;
    font-size: 0.83rem;
    padding: 0.42rem 0.9rem;
    transition: background .18s var(--ease), color .18s var(--ease);
  }
  [data-testid="stTabs"] button[data-baseweb="tab"]:hover {
    background: var(--glass);
    color: var(--text);
  }
  [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, rgba(240, 43, 219, 0.30), rgba(139, 92, 246, 0.18));
    border-color: rgba(240, 43, 219, 0.38);
    color: #FFF0FC;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
  }
  [data-testid="stTabs"] [data-baseweb="tab-highlight"] { display: none; }
  [data-testid="stTabs"] [data-baseweb="tab-border"] { display: none; }

  /* Streamlit 1.6x renders tabs with React Aria roles rather than BaseWeb
     attributes, so the pill styling is defined for both. */
  [data-testid="stTabs"] [role="tablist"] {
    display: inline-flex;
    gap: 0.35rem;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--border-soft);
    padding: 0.32rem;
    border-radius: 14px;
    width: auto;
  }
  [data-testid="stTabs"] [role="tab"] {
    border-radius: 10px;
    border: 1px solid transparent;
    padding: 0.4rem 0.95rem;
    cursor: pointer;
    transition: background .18s var(--ease), color .18s var(--ease), border-color .18s var(--ease);
  }
  [data-testid="stTabs"] [role="tab"] p {
    color: var(--text-2) !important;
    font-family: "Inter", sans-serif;
    font-weight: 600;
    font-size: 0.83rem;
    margin: 0;
  }
  [data-testid="stTabs"] [role="tab"]:hover { background: var(--glass); }
  [data-testid="stTabs"] [role="tab"]:hover p { color: var(--text) !important; }
  [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, rgba(240, 43, 219, 0.30), rgba(139, 92, 246, 0.18));
    border-color: rgba(240, 43, 219, 0.38);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
  }
  [data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: #FFF0FC !important; }
  [data-testid="stTabs"] .react-aria-SelectionIndicator { display: none; }

  /* -------------------------------------------------------------- metric -- */
  [data-testid="stMetric"] {
    background:
      radial-gradient(140% 120% at 0% 0%, rgba(240, 43, 219, 0.09), transparent 60%),
      linear-gradient(160deg, rgba(33, 23, 43, 0.72), rgba(23, 17, 31, 0.55));
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.15rem;
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    box-shadow: var(--shadow);
    transition: transform .2s var(--ease), border-color .2s var(--ease), box-shadow .2s var(--ease);
  }
  [data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    border-color: var(--border-magenta);
    box-shadow: 0 22px 52px -26px rgba(0, 0, 0, 0.9), 0 0 26px -6px var(--glow-magenta);
  }
  [data-testid="stMetricLabel"] p {
    color: var(--muted) !important;
    font-size: 0.68rem !important;
    font-weight: 600;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    white-space: normal !important;
    overflow-wrap: break-word;
    line-height: 1.35;
  }
  [data-testid="stMetricValue"] {
    font-family: "Manrope", sans-serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.025em;
  }
  [data-testid="stMetricDelta"] { font-size: 0.76rem; }

  /* --------------------------------------------------------- dataframes -- */
  [data-testid="stDataFrame"],
  [data-testid="stDataFrameResizable"] {
    border: 1px solid var(--border);
    border-radius: 16px;
    overflow: hidden;
    background: rgba(23, 17, 31, 0.55);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
  }

  /* ------------------------------------------------- charts and code ---- */
  [data-testid="stPlotlyChart"] {
    background: linear-gradient(160deg, rgba(255, 255, 255, 0.05), rgba(23, 17, 31, 0.45));
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.55rem 0.6rem 0.2rem;
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    box-shadow: var(--shadow);
  }
  [data-testid="stCode"] pre {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
  }
  [data-testid="stCode"] code { color: #E9B8FF !important; font-size: 0.8rem; }

  /* -------------------------------------------------------------- forms -- */
  [data-testid="stForm"] {
    background: rgba(23, 17, 31, 0.55);
    border: 1px solid var(--border) !important;
    border-radius: 20px;
    padding: 1.1rem 1.2rem 1.25rem;
    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
  }

  /* ------------------------------------------------------------- alerts -- */
  [data-testid="stAlert"] {
    border-radius: 14px;
    border: 1px solid var(--border);
    background: rgba(23, 17, 31, 0.6);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    color: var(--text-2);
  }
  [data-testid="stAlert"] p { color: var(--text-2); }
  [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    background: rgba(192, 132, 252, 0.10);
    border-color: rgba(192, 132, 252, 0.32);
  }
  [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
    background: rgba(139, 92, 246, 0.12);
    border-color: rgba(139, 92, 246, 0.32);
  }
  [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
    background: rgba(217, 70, 239, 0.10);
    border-color: rgba(217, 70, 239, 0.32);
  }
  [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
    background: rgba(255, 255, 255, 0.045);
    border-color: var(--border);
  }

  /* ------------------------------------------------------------ progress -- */
  [data-testid="stProgress"] > div { background: rgba(255, 255, 255, 0.07) !important; border-radius: 999px; }
  [data-testid="stProgress"] div[role="progressbar"] > div {
    background: linear-gradient(90deg, var(--magenta), var(--violet)) !important;
  }
  [data-testid="stSpinner"] i { border-top-color: var(--magenta) !important; }

  /* ------------------------------------------------------------ uploader -- */
  [data-testid="stFileUploaderDropzone"] {
    background: rgba(255, 255, 255, 0.03);
    border: 1px dashed rgba(255, 255, 255, 0.18);
    border-radius: 16px;
    transition: border-color .18s var(--ease), background .18s var(--ease);
  }
  [data-testid="stFileUploaderDropzone"]:hover {
    border-color: rgba(240, 43, 219, 0.45);
    background: rgba(240, 43, 219, 0.05);
  }
  [data-testid="stFileUploaderDropzone"] p { color: var(--muted); font-size: 0.8rem; }

  /* Bordered containers used as cards. */
  [data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: var(--radius) !important;
    border-color: var(--border) !important;
    background: linear-gradient(165deg, rgba(33, 23, 43, 0.65), rgba(23, 17, 31, 0.5));
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    box-shadow: var(--shadow);
  }

  /* ---------------------------------------------------------------- chat -- */
  [data-testid="stChatMessage"] {
    background: linear-gradient(160deg, rgba(33, 23, 43, 0.72), rgba(23, 17, 31, 0.6));
    border: 1px solid var(--border);
    border-radius: 22px 22px 22px 6px;
    padding: 1rem 1.15rem;
    backdrop-filter: blur(24px) saturate(145%);
    -webkit-backdrop-filter: blur(24px) saturate(145%);
    box-shadow: 0 18px 44px -26px rgba(0, 0, 0, 0.9), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    animation: msg-in .32s var(--ease) both;
    margin-bottom: 0.75rem;
  }
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse;
    margin-left: auto;
    width: fit-content;
    max-width: min(100%, 760px);
    background: linear-gradient(135deg, rgba(240, 43, 219, 0.22), rgba(139, 92, 246, 0.16));
    border-color: var(--border-magenta);
    border-radius: 22px 22px 6px 22px;
    box-shadow: 0 18px 44px -26px var(--glow-magenta), inset 0 1px 0 rgba(255, 255, 255, 0.10);
  }
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    max-width: 100%;
  }
  [data-testid="stChatMessageAvatarUser"],
  [data-testid="stChatMessageAvatarAssistant"] {
    background: linear-gradient(135deg, rgba(240, 43, 219, 0.30), rgba(139, 92, 246, 0.16));
    border: 1px solid rgba(240, 43, 219, 0.40);
    border-radius: 14px;
    color: #FFD6F8;
  }
  [data-testid="stChatMessage"] p { color: #EDE6F3; }

  [data-testid="stChatInput"],
  [data-testid="stChatInputContainer"] > div {
    background: rgba(13, 10, 20, 0.86) !important;
    border: 1px solid var(--border) !important;
    border-radius: 20px !important;
    backdrop-filter: blur(28px) saturate(150%);
    -webkit-backdrop-filter: blur(28px) saturate(150%);
    box-shadow: 0 20px 48px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    transition: border-color .18s var(--ease), box-shadow .18s var(--ease);
  }
  [data-testid="stChatInput"]:focus-within {
    border-color: rgba(240, 43, 219, 0.55) !important;
    box-shadow: 0 20px 48px rgba(0, 0, 0, 0.5), 0 0 0 3px rgba(240, 43, 219, 0.18),
                0 0 30px -6px var(--glow-magenta) !important;
  }
  [data-testid="stChatInput"] textarea {
    color: var(--text) !important;
    background: transparent !important;
    font-size: 0.92rem;
    caret-color: var(--magenta);
  }
  [data-testid="stChatInput"] button {
    background: linear-gradient(135deg, #F02BDB, #D946EF) !important;
    border-radius: 14px !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.26) !important;
    box-shadow: 0 8px 24px rgba(240, 43, 219, 0.40), inset 0 1px 0 rgba(255, 255, 255, 0.35);
    transition: filter .18s var(--ease), transform .18s var(--ease), box-shadow .18s var(--ease);
  }
  [data-testid="stChatInput"] button:hover {
    filter: brightness(1.1);
    transform: translateY(-1px);
    box-shadow: 0 10px 30px rgba(240, 43, 219, 0.55);
  }
  [data-testid="stChatInput"] button svg { fill: #FFFFFF !important; color: #FFFFFF !important; }
  [data-testid="stBottom"] > div {
    background: linear-gradient(180deg, rgba(8, 7, 13, 0) 0%, rgba(8, 7, 13, 0.92) 46%, rgba(8, 7, 13, 0.98) 100%) !important;
  }

  /* ---------------------------------------------------------- animations -- */
  @keyframes glass-in {
    from { opacity: 0; transform: translateY(10px) scale(0.995); }
    to   { opacity: 1; transform: none; }
  }
  @keyframes msg-in {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: none; }
  }

  /* Browsers without backdrop-filter get a more opaque surface (readable). */
  @supports not ((backdrop-filter: blur(1px)) or (-webkit-backdrop-filter: blur(1px))) {
    .campus-hero, [data-testid="stMetric"], [data-testid="stChatMessage"],
    [data-testid="stExpander"] details, [data-testid="stForm"], .campus-answer,
    [data-testid="stVerticalBlockBorderWrapper"] {
      background: #17111F;
    }
    [data-testid="stSidebar"] { background: #0A0810; }
  }

  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      animation-duration: 0.001ms !important;
      animation-iteration-count: 1 !important;
      transition-duration: 0.001ms !important;
      scroll-behavior: auto !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:has(.campus-service):hover,
    [data-testid="stVerticalBlock"]:has(.campus-service):hover { transform: none; }
  }

  @media (max-width: 900px) {
    .campus-hero { padding: 1.5rem 1.3rem; border-radius: 20px; }
    .campus-hero h1 { font-size: 1.85rem; }
    .campus-hero p.campus-sub { font-size: 0.88rem; }
    [data-testid="stMetricValue"] { font-size: 1.3rem; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
      max-width: 100%;
    }
    .campus-service-desc { min-height: 0; }
  }
</style>
"""
)


def inject_theme() -> None:
    """Inject the design system once per page render."""
    st.markdown(
        _CSS_TEMPLATE.substitute(
            background=COLOR_BACKGROUND,
            accent=COLOR_ACCENT,
            text=COLOR_TEXT,
            muted=COLOR_TEXT_MUTED,
            success=COLOR_SUCCESS,
            warning=COLOR_WARNING,
            danger=COLOR_DANGER,
            border=COLOR_BORDER,
        ),
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Reusable blocks
# ---------------------------------------------------------------------------

_WARNING_ICON = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'stroke="#C084FC" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0Z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
)

_FALLBACK_ICON = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'stroke="#FFA8F4" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/>'
    '<line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
)


def render_header(
    title: str,
    subtitle: str,
    chips: Sequence[str] = (),
    eyebrow: str = "Campus Service Chatbot",
) -> None:
    """Render the glass hero panel with an eyebrow line, spotlight and chips."""
    chip_html = "".join(
        f'<span class="campus-chip">{html.escape(chip)}</span>' for chip in chips
    )
    st.markdown(
        f"""
        <div class="campus-hero">
          <span class="campus-spotlight"></span>
          <div class="campus-eyebrow">{html.escape(eyebrow)}</div>
          <h1>{html.escape(title)}</h1>
          <p class="campus-sub">{html.escape(subtitle)}</p>
          {"<div class='campus-chips'>" + chip_html + "</div>" if chip_html else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_head(title: str, subtitle: str = "") -> None:
    """Render a section title with an optional muted description."""
    body = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f'<div class="campus-section-head"><h3>{html.escape(title)}</h3>{body}</div>',
        unsafe_allow_html=True,
    )


def render_demo_notice() -> None:
    """State clearly that the knowledge base is demonstration data."""
    st.markdown(
        f"""
        <div class="campus-notice">
          {_WARNING_ICON}
          <div>
            <strong>Demonstration data:</strong> answers come from a 100-question
            sample FAQ dataset created for this project. They are not official
            university policy - always confirm details with the relevant office.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_badge(text: str, kind: str = "ok") -> None:
    """Render a small status pill (``kind`` is ``ok`` or ``warn``)."""
    css = "ok" if kind == "ok" else "warn"
    st.markdown(
        f'<span class="campus-badge {css}">{html.escape(text)}</span>',
        unsafe_allow_html=True,
    )


def render_answer_card(answer_text: str) -> None:
    """Render a looked-up answer in a readable glass card."""
    paragraphs = [
        html.escape(paragraph).replace("\n", "<br>")
        for paragraph in str(answer_text).split("\n\n")
        if paragraph.strip()
    ]
    body = "".join(f"<p>{paragraph}</p>" for paragraph in paragraphs)
    st.markdown(f'<div class="campus-answer">{body}</div>', unsafe_allow_html=True)


def render_fallback_card(
    answer_text: str, best_candidate: Mapping[str, Any] | None = None
) -> None:
    """Render the no-confident-match response, styled distinctly from answers."""
    detail = ""
    if best_candidate:
        detail = (
            "<p class='campus-meta'>Closest candidate: "
            f"{html.escape(str(best_candidate.get('faq_id', '')))} "
            f"at score {float(best_candidate.get('score', 0.0)):.3f}, "
            f"below the {html.escape(str(best_candidate.get('algorithm', '')))} "
            "threshold.</p>"
        )
    st.markdown(
        f"""
        <div class="campus-fallback">
          <h4>{_FALLBACK_ICON} No confident match</h4>
          <p>{html.escape(str(answer_text))}</p>
          {detail}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_answer_meta(meta: Mapping[str, Any]) -> None:
    """One-line provenance under an answer."""
    st.markdown(
        (
            f'<div class="campus-meta">'
            f"{html.escape(str(meta.get('category') or 'Uncategorised'))} &middot; "
            f"{html.escape(str(meta.get('faq_id') or '-'))} &middot; "
            f"score {float(meta.get('score') or 0.0):.3f} &middot; "
            f"{html.escape(str(meta.get('algorithm_label') or ''))} &middot; "
            f"answered in {float(meta.get('response_time_ms') or 0.0):.0f} ms"
            f"</div>"
        ),
        unsafe_allow_html=True,
    )


def render_match_details(meta: Mapping[str, Any]) -> None:
    """Expandable panel: matched FAQ, score, threshold, terms and cascade trace."""
    with st.expander("Source and retrieval details", expanded=False):
        st.markdown(f"**{meta.get('matched_question') or 'No FAQ matched'}**")
        cols = st.columns(3)
        cols[0].metric("Similarity score", f"{float(meta.get('score') or 0.0):.3f}")
        cols[1].metric("Threshold", f"{float(meta.get('threshold') or 0.0):.2f}")
        cols[2].metric("Retrieval time", f"{float(meta.get('retrieval_time_ms') or 0.0):.1f} ms")

        terms = meta.get("matched_terms") or []
        if terms:
            st.caption("Query words found in this FAQ: " + ", ".join(str(t) for t in terms))
        else:
            st.caption(
                "No query words were shared with this FAQ - the match came from "
                "meaning (sentence embeddings), not wording."
            )

        attempts = meta.get("attempts") or []
        if len(attempts) > 1 or (attempts and attempts[0].get("reason")):
            st.caption("Algorithms tried, in order:")
            st.dataframe(
                [
                    {
                        "algorithm": attempt.get("algorithm"),
                        "score": round(float(attempt.get("score") or 0.0), 4),
                        "threshold": round(float(attempt.get("threshold") or 0.0), 3),
                        "confident": bool(attempt.get("is_confident")),
                        "note": attempt.get("reason") or "",
                    }
                    for attempt in attempts
                ],
                hide_index=True,
            )

        st.caption(
            "Scores are cosine/keyword similarity values between 0 and 1. "
            "They are not calibrated probabilities."
        )
        st.caption(f"Query ID {meta.get('query_id') or '-'} · {meta.get('timestamp') or ''}")


def render_service_grid(
    cards: Sequence[Mapping[str, Any]],
    on_select: Callable[[str], None],
    columns: int = 3,
) -> None:
    """Render glass service cards whose buttons submit a real chat query.

    ``cards`` entries carry ``key``, ``title``, ``description``, ``icon``
    (inline SVG markup), ``cta`` and ``query``. ``on_select`` receives the
    query string and is expected to route it through the chatbot engine.
    """
    rows = [list(cards)[index : index + columns] for index in range(0, len(cards), columns)]
    for row in rows:
        cols = st.columns(columns, gap="medium")
        for col_index, card in enumerate(row):
            with cols[col_index]:
                with st.container(border=True, key=f"service-card-{card['key']}"):
                    st.markdown(
                        f"""
                        <div class="campus-service">
                          <div class="campus-service-icon">{card["icon"]}</div>
                          <div class="campus-service-title">{html.escape(str(card["title"]))}</div>
                          <p class="campus-service-desc">{html.escape(str(card["description"]))}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.button(
                        str(card["cta"]),
                        key=f"service_{card['key']}",
                        width="stretch",
                        on_click=on_select,
                        args=(str(card["query"]),),
                    )


def render_back_to_site() -> None:
    """Sidebar link back to the landing page (call inside ``st.sidebar``)."""
    st.divider()
    st.markdown(
        '<a class="campus-back" href="'
        f'{html.escape(settings.landing_page_url, quote=True)}">'
        "&larr; Back to site</a>",
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Small footer identifying the project and its constraints."""
    st.markdown(
        '<div class="campus-footer">Campus Service Chatbot · local retrieval '
        "(keyword / TF-IDF / MiniLM embeddings) · demonstration dataset</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def apply_chart_theme(figure: Any, height: int | None = None) -> Any:
    """Apply the dark glass chart styling to a Plotly figure (returns it)."""
    if height is not None:
        figure.update_layout(height=height)
    figure.update_layout(
        template=None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        bargap=0.42,
        bargroupgap=0.12,
        font=dict(
            family="Inter, Segoe UI, sans-serif",
            color=COLOR_TEXT_MUTED,
            size=12,
        ),
        title=dict(font=dict(color=COLOR_TEXT, size=14)),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(0,0,0,0)",
            font=dict(color=COLOR_TEXT_MUTED, size=11),
        ),
        hoverlabel=dict(
            bgcolor="#17111F",
            bordercolor="rgba(240,43,219,0.28)",
            font=dict(color=COLOR_TEXT, size=12),
        ),
    )
    figure.update_xaxes(
        gridcolor="rgba(255,255,255,0.06)",
        linecolor="rgba(255,255,255,0.10)",
        zeroline=False,
        tickfont=dict(color=COLOR_TEXT_MUTED, size=11),
        title_font=dict(color=COLOR_TEXT_MUTED, size=12),
    )
    figure.update_yaxes(
        gridcolor="rgba(255,255,255,0.06)",
        linecolor="rgba(255,255,255,0.10)",
        zeroline=False,
        tickfont=dict(color=COLOR_TEXT_MUTED, size=11),
        title_font=dict(color=COLOR_TEXT_MUTED, size=12),
    )
    return figure
