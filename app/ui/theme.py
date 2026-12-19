"""Apply local typography and a compact dashboard layout."""

from io import BytesIO

from PIL import Image, ImageDraw, ImageFont
import streamlit as st


def theme() -> None:
    st.html("""
    <style>
    .stApp {font-family: "Segoe UI", Arial, sans-serif;}
    .stApp h1,.stApp h2,.stApp h3,.ct-value {font-family: Georgia, Cambria, serif; letter-spacing:-.03em;}
    .stApp h1 {font-size:clamp(2.05rem, 5vw, 3.35rem); line-height:1.05;}
    .stMainBlockContainer {max-width:1240px; padding-top:5.5rem;}
    header.stAppHeader {background:white; border-bottom:1px solid #e3e6ea;}
    header.stAppHeader .stLogo {max-width:155px; object-fit:contain;}
    header.stAppHeader a[aria-current="page"] {background:#e6eeea; color:#1b4d3a;}
    @media (min-width: 950px) {
      header.stAppHeader .rc-overflow {justify-content:center; padding-right:90px;}
    }
    .ct-action {display:inline-block; padding:.55rem 1rem; background:#1b4d3a;
                color:white !important; border-radius:.55rem; text-decoration:none; font-weight:600;}
    .ct-action:focus-visible {outline:3px solid #b45309; outline-offset:3px;}
    .ct-eyebrow,.ct-label {font:700 .7rem "Segoe UI",Arial,sans-serif; letter-spacing:.09em; text-transform:uppercase; color:#59665f;}
    .ct-eyebrow {color:#964807;}
    .ct-card {background:white; border:1px solid #e3e6ea; border-radius:14px; padding:24px;
              box-shadow:0 4px 12px #1b30220a;}
    .ct-stat-grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,170px),1fr)); gap:12px;}
    .ct-value {font-size:clamp(1.5rem, 3vw, 2.25rem); line-height:1.35; overflow-wrap:anywhere;}
    .ct-caption {color:#6b7280; font-size:.84rem;}
    .ct-icon {width:30px;height:30px;display:grid;place-items:center;background:#e6eeea;color:#1b4d3a;
              border-radius:8px;margin-bottom:12px; font-weight:bold;}
    [class*="st-key-card_"] {background:white; box-shadow:0 4px 12px #1b30220a;
                             border-radius:14px; padding:8px;}
    .st-key-about {position:fixed; top:.5rem; right:3rem; width:max-content; z-index:1000001;}
    @media(max-width:620px) {
      header.stAppHeader .stLogo {max-width:105px;}
      header.stAppHeader .rc-overflow {padding-right:80px;}
      .st-key-about {right:2.3rem;}
    }
    .ct-chip {display:inline-block; width:1rem;height:1rem; border:1px solid #777; border-radius:4px;
              vertical-align:middle; margin-right:.35rem;}
    </style>
    """)
    from .workspace_style import workspace_style
    workspace_style()


def brand(name: str, green: list[int]) -> tuple[BytesIO, BytesIO]:
    """Build a local wordmark using system fonts and the configured initial."""
    def font(filename: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        try:
            return ImageFont.truetype(filename, size)
        except OSError:
            return ImageFont.load_default(size=size)

    icon = Image.new("RGBA", (72, 72))
    draw = ImageDraw.Draw(icon)
    draw.rounded_rectangle((1, 1, 70, 70), radius=16, fill=tuple(green))
    draw.text((36, 35), name[0], font=font("georgia.ttf", 47), fill="white", anchor="mm")
    face = font("segoeuib.ttf", 33)
    wordmark = Image.new("RGBA", (92 + int(face.getlength(name)), 72))
    wordmark.paste(icon, (0, 0))
    ImageDraw.Draw(wordmark).text((88, 35), name, fill="#1b3327", font=face, anchor="lm")
    streams = [BytesIO(), BytesIO()]
    for image, stream in zip((wordmark, icon), streams):
        image.save(stream, format="PNG")
        stream.seek(0)
    return streams[0], streams[1]
