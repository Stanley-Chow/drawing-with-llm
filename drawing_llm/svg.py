"""A small SVG dialect shared by the generators and the local evaluator."""

import re
from io import BytesIO
from xml.etree import ElementTree as ET

from PIL import Image, ImageOps
from resvg_py import svg_to_bytes

LIMIT = 10_000
NS = "http://www.w3.org/2000/svg"
_SHAPES = {
    "svg": {"width", "height", "viewBox"},
    "g": set(),
    "path": {"d"},
    "rect": {"x", "y", "width", "height", "rx", "ry"},
    "circle": {"cx", "cy", "r"},
    "ellipse": {"cx", "cy", "rx", "ry"},
    "line": {"x1", "y1", "x2", "y2"},
    "polygon": {"points"},
    "polyline": {"points"},
}
_COMMON = {
    "fill",
    "stroke",
    "stroke-width",
    "transform",
    "opacity",
    "stroke-linejoin",
    "stroke-linecap",
    "fill-opacity",
    "stroke-opacity",
}
_PAINT = re.compile(r"#[a-fA-F0-9]{3}(?:[a-fA-F0-9]{3})?|[a-zA-Z]+")
_NUM = r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"


def validate_svg(svg: str) -> None:
    """Reject unsupported markup before rendering. This is a local subset check."""
    if len(svg.encode("utf-8")) > LIMIT:
        raise ValueError("SVG exceeds 10,000 bytes")
    if "<!" in svg or "<?" in svg or "&" in svg:
        raise ValueError("XML directives and entities are not supported")
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as exc:
        raise ValueError("Malformed SVG") from exc
    if root.tag != f"{{{NS}}}svg":
        raise ValueError("Expected an SVG document with a namespace")
    if len(root) == 0:
        raise ValueError("Empty SVG")
    for node in root.iter():
        tag = node.tag.removeprefix(f"{{{NS}}}")
        if (
            tag not in _SHAPES
            or node.tag != f"{{{NS}}}{tag}"
            or (node is not root and tag == "svg")
        ):
            raise ValueError(f"Unsupported element: {tag}")
        if (node.text or "").strip() or (node.tail or "").strip():
            raise ValueError("Text content is not supported")
        for key, value in node.attrib.items():
            if key not in _SHAPES[tag] | _COMMON or "url" in value.lower() or ":" in value:
                raise ValueError(f"Unsupported attribute or reference: {key}")
            if key in {"fill", "stroke"} and not _PAINT.fullmatch(value):
                raise ValueError("Expected a named color, hex color or none")
            if key == "d" and not re.fullmatch(r"\s*[Mm][MmZzLlHhVvCcSsQqTtAa0-9eE.,+\s-]+", value):
                raise ValueError("Unsupported path data")
            if key in {"width", "height"} and not re.fullmatch(_NUM, value):
                raise ValueError("Expected numeric dimensions")
            if node is root and key in {"width", "height"} and not 0 < float(value) <= 16384:
                raise ValueError("Invalid canvas size")


def render(svg: str, size: int = 384) -> Image.Image:
    """Fit the drawing on an opaque square canvas without stretching it."""
    validate_svg(svg)
    png = svg_to_bytes(
        svg_string=svg, width=size, height=size, background="#fff", skip_system_fonts=True
    )
    with Image.open(BytesIO(png)) as image:
        return ImageOps.pad(image.convert("RGB"), (size, size), color="white")
