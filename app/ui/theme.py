"""Apply local typography and a compact dashboard layout."""

import streamlit as st


def theme() -> None:
    st.html("""
    <style>
    :root {--ct-forest:#173f32;--ct-green:#1b4d3a;--ct-sage:#e8f0e9;--ct-paper:#f6f8f5;--ct-line:#dce5dd;}
    .ct-skeleton {height:7rem;border-radius:16px;background:linear-gradient(110deg,#dfeae0 25%,#f7faf6 45%,#dfeae0 65%);background-size:250% 100%;}
    @media(prefers-reduced-motion:no-preference) {
      @keyframes ct-load {to {background-position:-200% 0}}
      .ct-skeleton {animation:ct-load 1.6s linear infinite}
    }
    .stApp .st-key-card_hero {background:linear-gradient(115deg,#fff 35%,#e6efe3);border-left:5px solid var(--ct-green);padding:clamp(12px,2vw,30px)}
    .stApp [data-testid="stFileUploaderDropzone"] {border:1px dashed #70957f;background:#f2f7f1;border-radius:14px}
    .stApp [data-testid="stMetric"] {padding:14px 18px;border-radius:13px;background:#e8f0e9;color:#173f32}
    .stApp {font-family:Inter,"Segoe UI",Arial,sans-serif; background:var(--ct-paper); color:#17251e;}
    .stApp h1,.stApp h2,.stApp h3,.ct-value {font-family:Inter,"Segoe UI",Arial,sans-serif; letter-spacing:-.025em; font-weight:650;}
    .stApp h1 {font-size:clamp(1.8rem, 4vw, 2.65rem); line-height:1.1;}
    .stMainBlockContainer {max-width:1440px; padding-top:2.1rem; padding-bottom:4rem;}
    .stApp [data-testid="stSlider"] [role="slider"] {background:var(--ct-green)}
    .stApp [data-testid="stDownloadButton"] button {border-color:#93b4a4;color:var(--ct-forest);border-radius:10px}
    .stApp [data-testid="stDownloadButton"] button:hover {background:var(--ct-sage);border-color:var(--ct-green)}
    @media(max-width:620px) {
      .stMainBlockContainer {padding:1rem .9rem 3rem}
      .ct-stat-grid {grid-template-columns:repeat(2,minmax(0,1fr))}
      .stApp .ct-stat-grid .ct-card {padding:13px}
      .stApp [data-testid="stDownloadButton"] button {width:100%;min-height:44px}
    }
    .ct-action {display:inline-block; padding:.65rem 1.05rem; background:#1b4d3a;
                color:white !important; border-radius:.55rem; text-decoration:none; font-weight:600;}
    .ct-action:focus-visible {outline:3px solid #b45309; outline-offset:3px;}
    .ct-eyebrow,.ct-label {font:700 .7rem "Segoe UI",Arial,sans-serif; letter-spacing:.09em; text-transform:uppercase; color:#59665f;}
    .ct-eyebrow {color:#964807;}
    .ct-card {background:white; border:1px solid var(--ct-line); border-radius:16px; padding:22px;
              box-shadow:0 4px 12px #1b30220a;}
    .ct-stat-grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,170px),1fr)); gap:12px;}
    .ct-value {font-size:clamp(1.5rem, 3vw, 2.25rem); line-height:1.35; overflow-wrap:anywhere;}
    .ct-caption {color:#6b7280; font-size:.84rem;}
    .ct-icon {width:30px;height:30px;display:grid;place-items:center;background:#e6eeea;color:#1b4d3a;
              border-radius:8px;margin-bottom:12px; font-weight:bold;}
    [class*="st-key-card_"] {background:white; box-shadow:0 4px 16px #1b30220a;
                             border:1px solid var(--ct-line); border-radius:16px; padding:10px;}
    @media(prefers-reduced-motion:reduce) {
      *,*::before,*::after {animation-duration:.01ms !important;animation-iteration-count:1 !important;scroll-behavior:auto !important;transition-duration:.01ms !important;}
    }
    .ct-chip {display:inline-block; width:1rem;height:1rem; border:1px solid #777; border-radius:4px;
              vertical-align:middle; margin-right:.35rem;}
    @media (prefers-reduced-motion: no-preference) {
      @keyframes ct-enter {
        from { opacity: 0; transform: translateY(7px); }
        to   { opacity: 1; transform: translateY(0); }
      }
      @keyframes ct-fade {
        from { opacity: 0; }
        to   { opacity: 1; }
      }
      .ct-card, [class*="st-key-card_"] {
        animation: ct-enter 240ms ease-out both;
        transition: box-shadow 240ms ease-out, translate 240ms ease-out;
      }
      .ct-stat-grid .ct-card:nth-child(2), .st-key-card_image_1 { animation-delay: 45ms; }
      .ct-stat-grid .ct-card:nth-child(3), .st-key-card_image_2 { animation-delay: 90ms; }
      .ct-stat-grid .ct-card:nth-child(4), .st-key-card_scores { animation-delay: 135ms; }
      .st-key-card_explanation { animation-delay: 165ms; }
      .ct-card:hover, [class*="st-key-card_"]:hover {
        translate: 0 -2px;
        box-shadow: 0 7px 16px #1b30220a;
      }
      .stApp button, .ct-action, [data-testid="stFileUploaderDropzone"] {
        transition: translate 240ms ease-out, box-shadow 240ms ease-out;
      }
      .stApp button:hover:not(:disabled), .ct-action:hover,
      [data-testid="stFileUploaderDropzone"]:focus-within {
        translate: 0 -2px;
        box-shadow: 0 7px 16px #1b30220a;
      }
      [data-testid="stSpinner"], [role="tabpanel"],
      [data-testid="stFileUploader"], [data-testid="stImage"] {
        animation: ct-fade 280ms ease-out both;
      }
    }
    </style>
    """)
    from .workspace_style import workspace_style
    workspace_style()
