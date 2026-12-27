"""Shared TV app icon drawing for webOS and Tizen packages."""

from PIL import Image, ImageDraw


def draw_icon(size):
    """A drawn icon (not blank): a gold TV on a violet rounded card."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    inset = size // 10
    # Violet card
    d.rounded_rectangle([inset, inset, size - inset, size - inset],
                        radius=size // 8, fill=(59, 13, 122, 255))
    # TV body (gold)
    tx0, ty0 = int(size * 0.22), int(size * 0.26)
    tx1, ty1 = int(size * 0.78), int(size * 0.62)
    d.rounded_rectangle([tx0, ty0, tx1, ty1], radius=max(2, size // 20), fill=(251, 191, 36, 255))
    # Screen (dark)
    m = max(2, size // 22)
    d.rounded_rectangle([tx0 + m, ty0 + m, tx1 - m, ty1 - m],
                        radius=max(1, size // 40), fill=(16, 21, 36, 255))
    # Play triangle on the screen
    cx, cy = (tx0 + tx1) // 2, (ty0 + ty1) // 2
    r = size // 10
    d.polygon([(cx - r // 2, cy - r), (cx - r // 2, cy + r), (cx + r, cy)], fill=(255, 255, 255, 255))
    # Stand (gold)
    leg = max(2, size // 20)
    d.rectangle([int(size * 0.44), ty1 + 1, int(size * 0.44) + leg, int(size * 0.78)], fill=(251, 191, 36, 255))
    d.rectangle([int(size * 0.34), int(size * 0.78), int(size * 0.66), int(size * 0.78) + leg],
                fill=(251, 191, 36, 255))
    return img
