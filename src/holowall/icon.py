"""The app icon, drawn in code so there are no binary assets to ship."""

from __future__ import annotations

from PIL import Image, ImageDraw


def make_icon(size: int = 64) -> Image.Image:
    s = size
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = max(1, s // 16)
    d.rounded_rectangle([pad, pad, s - pad - 1, s - pad - 1], radius=s // 5, fill=(12, 16, 30, 255))

    cyan = (64, 210, 255, 255)
    lw = max(1, s // 22)
    outer = (s * 0.16, s * 0.16, s * 0.84, s * 0.84)
    inner = (s * 0.36, s * 0.34, s * 0.64, s * 0.58)
    d.rectangle(inner, outline=cyan, width=lw)
    for (x0, y0), (x1, y1) in [
        ((outer[0], outer[1]), (inner[0], inner[1])),
        ((outer[2], outer[1]), (inner[2], inner[1])),
        ((outer[0], outer[3]), (inner[0], inner[3])),
        ((outer[2], outer[3]), (inner[2], inner[3])),
    ]:
        d.line([(x0, y0), (x1, y1)], fill=cyan, width=lw)

    r = s * 0.09
    cx, cy = s * 0.5, s * 0.68
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 207, 64, 255))
    return img
