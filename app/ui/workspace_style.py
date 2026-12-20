"""Responsive layout shared by the analysis workspace and validation gallery."""

import streamlit as st


def workspace_style():
    st.html("""
    <style>
    .stApp {background:#f3f6f7;color:#102e34}
    .stApp .stMainBlockContainer {padding-bottom:3rem;max-width:1440px}
    .stApp .stMainBlockContainer:has(#ct-topnav) {padding-top:1rem}
    .stApp .st-key-card_normal [data-testid="stImage"] img {max-height:480px;object-fit:contain;background:black}
    .stApp :is(.st-key-card_normal,[class*="st-key-card_image_"]) img {border-radius:12px}
    .stApp .st-key-ct_intake [data-testid="stFileUploaderDropzone"] small {white-space:normal}
    .stApp .st-key-ct_intake [data-testid="stCaptionContainer"],
    .stApp .st-key-ct_gallery [data-testid="stCaptionContainer"] {opacity:1}
    .stApp #ct-topnav {margin:0 0 .35rem;padding:8px 14px;min-height:62px;border-radius:16px;
      background:white;border:1px solid #dce6e7;box-shadow:0 3px 12px #18383e07}
    .stApp #ct-topnav .ct-brand-mark {background:#095c59}
    .stApp #ct-topnav a[aria-current=page] {color:#075955;background:#e3f3ef;box-shadow:none}
    .stApp #ct-topnav a:hover {background:#edf6f5}
    .stApp .st-key-ct_intake {padding:clamp(22px,3vw,44px);border-radius:22px;
      color:#fff;background:radial-gradient(ellipse at 95% 135%,#117670 0,transparent 65%),
      linear-gradient(112deg,#0b2c36,#10484c);box-shadow:0 8px 22px #153a4410}
    .stApp .st-key-ct_intake h1 {font-size:clamp(1.8rem,3.1vw,2.75rem);padding:0 0 10px;line-height:1.12;color:#fff}
    .stApp .st-key-ct_intake [data-testid="stMarkdownContainer"] p {color:#d2e7e6;line-height:1.5;margin:0;max-width:48ch}
    .stApp .st-key-ct_intake [data-testid="stCaptionContainer"] p {font-size:.84rem;color:#dcf0ec}
    .ct-kicker,.stApp .ct-eyebrow {font-size:.72rem;letter-spacing:.13em;font-weight:700;color:#126561}
    .ct-kicker {color:#92e1ce;display:flex;align-items:center;gap:9px}
    .ct-kicker:before {content:"";width:24px;height:2px;background:currentColor}
    .stApp .st-key-ct_intake [data-testid="stFileUploaderDropzone"] {
      height:auto;min-height:108px;border:1px dashed #a9ded2;border-radius:15px;background:#f6fdfc;
      color:#14363b;padding:16px;flex-wrap:nowrap;gap:12px;justify-content:center}
    .stApp .st-key-ct_intake [data-testid="stFileUploaderDropzone"] button {
      background:#086460;color:white;border:0;font-weight:600;padding:10px 16px}
    .stApp .st-key-ct_intake [data-testid="stFileUploaderDropzone"] button p {color:white}
    .stApp .st-key-ct_intake [data-testid="stFileUploaderFile"] {color:white}
    .stApp .ct-library {display:flex;align-items:center;justify-content:space-between;gap:12px;margin-top:.65rem}
    .stApp .ct-library h2 {padding:0;font-size:1.45rem;letter-spacing:-.04em;color:#13333a}
    .ct-library span {font-size:.85rem;font-weight:600;color:#426065}
    .stApp .st-key-ct_samples button {display:flex;flex-direction:column;align-items:stretch;
      justify-content:start;gap:0;overflow:hidden;background:white;color:#12373b;
      padding:0;border:1px solid #d6e2e4;border-radius:15px;box-shadow:0 2px 6px #17353c08}
    .st-key-ct_samples button::before {content:"";display:block;width:100%;height:clamp(118px,11.4vw,168px);
      background-color:#000;background-size:contain;background-repeat:no-repeat;background-position:center}
    .stApp .st-key-ct_samples button p {padding:11px 14px;font-size:.98rem;line-height:1.45;
      text-align:left;font-weight:650;display:flex;align-items:center;gap:9px}
    .st-key-ct_samples button p::before,.ct-slice:before {content:"";width:9px;height:9px;border-radius:50%;
      display:inline-block;background:var(--spot,#14786b)}
    .st-key-pick_2,.st-key-pick_3,.ct-slice.Cyst {--spot:#2976c7}
    .st-key-pick_4,.st-key-pick_5,.ct-slice.Tumor {--spot:#d66227}
    .st-key-pick_6,.st-key-pick_7,.ct-slice.Stone {--spot:#bd8505}
    .st-key-ct_samples button p::after {content:"↗";margin-left:auto;color:#477177;font-size:1.1rem}
    .stApp .st-key-ct_samples button:hover {border-color:#168b80;box-shadow:0 6px 20px #145a5420;color:#07615e}
    .stApp button:focus-visible {outline:3px solid #20b3a9;outline-offset:3px}
    .stApp .st-key-ct_selection {background:white;border:1px solid #d7e3e5;padding:12px;border-radius:14px;text-align:center}
    .st-key-ct_selection [data-testid="stColumn"]:last-child [data-testid="stButton"] {text-align:right}
    .ct-slice {display:flex;align-items:center;gap:8px;font-weight:650;color:#14383d}
    .stApp .st-key-ct_gallery [class*="st-key-slice_"] {padding:12px;border-radius:16px;
      background:#fff;border:1px solid #dae4e6;box-shadow:0 3px 8px #223a4407}
    .st-key-ct_gallery [data-testid="stImage"] img {border-radius:10px}
    .st-key-ct_gallery [data-testid="stVerticalBlock"] {gap:.65rem}
    .st-key-ct_gallery [data-testid="stCaptionContainer"] p {color:#405e65;font-size:.84rem}
    .stApp .ct-card {border-color:#d7e3e5}
    .stApp .ct-icon {color:#086460;background:#e2f3ef}
    .stApp .ct-caption {color:#47636a}
    .stApp [data-testid="stDownloadButton"] button {color:#075e58;border-color:#9bc2bf}
    @media(max-width:1150px){
      .stApp #ct-topnav {grid-template-columns:1fr auto}
      .stApp #ct-topnav .ct-links,.stApp #ct-topnav .ct-about {display:none}
      .stApp #ct-topnav .ct-mobile {display:block;justify-self:end}
      .stApp #ct-topnav .ct-mobile .ct-mobile-panel {position:absolute;right:0;top:60px;display:grid;
        min-width:235px;padding:9px;background:white;border-radius:14px;box-shadow:0 12px 30px #173f3220}
    }
    @media(max-width:850px){
      .stApp :is(.st-key-ct_samples,.st-key-ct_gallery) [data-testid="stHorizontalBlock"] {
        display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
      .stApp :is(.st-key-ct_samples,.st-key-ct_gallery) [data-testid="stColumn"] {width:100%;min-width:0}
      .stApp .st-key-ct_selection [data-testid="stHorizontalBlock"] {display:grid;grid-template-columns:1fr 1fr;gap:6px}
      .stApp .st-key-ct_selection [data-testid="stColumn"] {width:100%;min-width:0}
      .stApp .st-key-ct_selection [data-testid="stColumn"]:nth-child(2){grid-column:1/-1;grid-row:1}
      .stApp .st-key-ct_intake [data-testid="stHorizontalBlock"] {display:grid;gap:18px}
      .stApp .st-key-ct_intake [data-testid="stColumn"] {width:100%}
    }
    @media(max-width:620px){
      .stApp #ct-topnav {padding:6px;gap:4px;min-height:52px}
      .stApp #ct-topnav .ct-brand {padding-inline:4px;font-size:.88rem;gap:7px}
      .stApp .st-key-ct_intake {padding:20px}
      .stApp .st-key-ct_intake [data-testid="stFileUploaderDropzone"] {flex-wrap:wrap}
      .stApp .st-key-ct_samples button p {font-size:.88rem;padding:10px;gap:6px}
      .stApp .ct-library h2 {font-size:1.2rem}
      .ct-library span {font-size:.76rem}
      .stApp .st-key-ct_gallery [class*="st-key-slice_"] {padding:8px}
    }
    .stApp .st-key-ct_native_nav {background:white;border:1px solid #d6e2e4;border-radius:16px;padding:10px 16px;gap:12px;align-items:center}
    .st-key-ct_native_nav [data-testid="stPageLink"] a {border-radius:9px;padding:8px 10px;color:#145653}
    .st-key-ct_native_nav [data-testid="stPageLink"] a:hover {background:#e3f3ef}
    @media(max-width:850px){.stApp .st-key-ct_native_nav {gap:4px;flex-wrap:wrap}}
    .st-key-ct_sample_buttons button {min-height:42px;border-radius:10px}
    .st-key-ct_sample_buttons button::before {content:none!important}
    .st-key-ct_sample_buttons button p::before,.st-key-ct_sample_buttons button p::after {content:none!important}
    </style>
    """)
