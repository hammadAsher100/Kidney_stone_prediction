"""Authoritative RGB palette for lesion visualizations. Pixel masks keep integer IDs."""

BACKGROUND = (0, 0, 0)
ANNOTATION_COLORS = {
    "Cyst": (0, 114, 178),
    "Tumor": (213, 94, 0),
    "Stone": (240, 228, 66),
}
DISPLAY_COLORS = {"Normal": (27, 77, 58), **ANNOTATION_COLORS}
