"""Generate the README's animated pipeline illustration with Pillow."""

from pathlib import Path
import math

from PIL import Image, ImageDraw, ImageFont


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main() -> None:
    titles = ["Upload", "Verify", "Classify", "Segment", "Visualize"]
    subtitles = ["JPG / PNG", "Input tiers", "ResNet-18", "U-Net", "Mask + overlay"]
    frames = []
    for frame in range(40):
        image = Image.new("RGB", (1000, 210), "#102D35")
        draw = ImageDraw.Draw(image)
        draw.text((26, 15), "KIDNEY CT ANALYZER", font=font(13, True), fill="#7EDDD0")
        progress = frame / 40 * 5
        for i, (title, subtitle) in enumerate(zip(titles, subtitles)):
            x = 26 + 196 * i
            active = i <= progress < i + 1
            fill = "#116E72" if active else "#21444B"
            outline = "#7EDDD0" if active else "#42646A"
            draw.rounded_rectangle((x, 51, x + 164, 155), radius=15, fill=fill, outline=outline, width=2)
            draw.text((x + 14, 62), f"0{i + 1}", font=font(13, True), fill="#8DE2D4")
            draw.text((x + 14, 82), title, font=font(22, True), fill="#FFFFFF")
            draw.text((x + 14, 117), subtitle, font=font(14), fill="#C0D9D9")
            if i < 4:
                draw.line((x + 166, 103, x + 190, 103), fill="#6CA8A7", width=2)
                draw.polygon([(x + 190, 103), (x + 184, 99), (x + 184, 107)], fill="#6CA8A7")
        draw.rounded_rectangle((26, 177, 974, 181), radius=2, fill="#36545B")
        end = 26 + int(948 * (frame + 1) / 40)
        draw.rounded_rectangle((26, 177, end, 181), radius=2, fill="#7EDDD0")
        frames.append(image)
    output = Path(__file__).parent / "assets" / "pipeline.gif"
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)


if __name__ == "__main__":
    main()
