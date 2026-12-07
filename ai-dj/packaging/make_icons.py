"""Draw the app icon (a vinyl record with a blue label) and write .png, .ico and .icns versions."""

import os

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))


def draw(size: int = 1024) -> Image.Image:
    s = size
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = s * 0.06
    d.rounded_rectangle([pad, pad, s - pad, s - pad], radius=s * 0.22, fill=(23, 26, 33, 255))
    c, r = s / 2, s * 0.36
    d.ellipse([c - r, c - r, c + r, c + r], fill=(12, 13, 16, 255))
    for k in range(6):  # grooves
        rr = r * (0.93 - k * 0.075)
        d.ellipse([c - rr, c - rr, c + rr, c + rr], outline=(42, 46, 56, 255), width=max(1, int(s * 0.006)))
    lr = r * 0.38
    d.ellipse([c - lr, c - lr, c + lr, c + lr], fill=(79, 140, 255, 255))
    d.pieslice([c - lr, c - lr, c + lr, c + lr], 200, 290, fill=(47, 191, 143, 255))
    hr = r * 0.06
    d.ellipse([c - hr, c - hr, c + hr, c + hr], fill=(23, 26, 33, 255))
    # tone arm
    w = int(s * 0.028)
    d.line([(s * 0.80, s * 0.18), (s * 0.80, s * 0.50), (s * 0.66, s * 0.66)], fill=(232, 234, 240, 255), width=w, joint="curve")
    d.ellipse([s * 0.80 - w * 1.4, s * 0.18 - w * 1.4, s * 0.80 + w * 1.4, s * 0.18 + w * 1.4], fill=(232, 234, 240, 255))
    return img


if __name__ == "__main__":
    img = draw()
    img.save(os.path.join(HERE, "icon.png"))
    img.save(os.path.join(HERE, "icon.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    img.save(os.path.join(HERE, "icon.icns"))
    print("icons written to", HERE)
