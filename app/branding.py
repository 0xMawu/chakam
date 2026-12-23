"""A church's own logo and colour, shown on its guest pages and posters."""
import re
import uuid
from io import BytesIO

from PIL import Image, ImageOps

from app import churches, images, object_storage, plans  # images: teaches Pillow the iPhone formats

MAX_LOGO_BYTES = 5 * 1024 * 1024
_LOGO_SIZE = (640, 320)
_COLOUR_RE = re.compile(r"#[0-9a-f]{6}")

# The page colours a church's colour has to be readable on (see style.css).
_LIGHT_PAGE, _DARK_PAGE = "#fbf6ee", "#1e1813"
_READABLE = 4.5


def clean_colour(text: str) -> str | None:
    text = (text or "").strip().lower()
    return text if _COLOUR_RE.fullmatch(text) else None


def _rgb(colour: str) -> tuple[int, ...]:
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def _brightness(colour: str) -> float:
    parts = [c / 255 for c in _rgb(colour)]
    red, green, blue = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast(a: str, b: str) -> float:
    high, low = sorted((_brightness(a), _brightness(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _readable_on(colour: str, page: str, towards: int) -> str:
    """The nearest shade of a colour that can be read on this page."""
    for step in range(21):
        shade = "#" + "".join(f"{round(c + (towards - c) * step / 20):02x}" for c in _rgb(colour))
        if contrast(shade, page) >= _READABLE:
            return shade
    return shade


def _text_on(colour: str) -> str:
    return max(("#ffffff", "#110c09"), key=lambda text: contrast(text, colour))


def for_church(church: dict | None) -> dict | None:
    """What the guest templates need, or None for Chakam's usual look."""
    if church is None or not (church["logo_key"] or church["brand_colour"]) or not plans.has_features(church["id"]):
        return None
    brand = {"name": church["name"], "logo": None, "colour": church["brand_colour"]}
    if church["logo_key"]:
        # The key changes with every upload, so an old logo is never shown.
        brand["logo"] = f"/church/{church['id']}/logo?v={church['logo_key'][-12:-4]}"
    if brand["colour"]:
        brand["light"] = _readable_on(brand["colour"], _LIGHT_PAGE, 0)
        brand["dark"] = _readable_on(brand["colour"], _DARK_PAGE, 255)
        brand["on_light"], brand["on_dark"] = _text_on(brand["light"]), _text_on(brand["dark"])
    return brand


def store_logo(church: dict, data: bytes, local_dir) -> str | None:
    """Save a new logo in place of the old one. Returns what's wrong, if anything."""
    if len(data) > MAX_LOGO_BYTES:
        return f"That logo is bigger than {MAX_LOGO_BYTES // (1024 * 1024)} MB."
    try:
        img = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGBA")
        img.thumbnail(_LOGO_SIZE, Image.LANCZOS)
    except Exception:
        return "Chakam couldn't read that logo. Use a PNG or JPEG picture."
    out = BytesIO()
    img.save(out, format="PNG")
    key = f"logos/{church['id']}/{uuid.uuid4().hex}.png"
    if not object_storage.put(key, out.getvalue(), local_dir=local_dir, content_type="image/png"):
        return "Your logo couldn't be saved. Please try again."
    churches.set_logo(church["id"], key)
    if church["logo_key"]:
        object_storage.delete(church["logo_key"], local_dir=local_dir)
    return None


def remove_logo(church: dict, local_dir) -> None:
    if church["logo_key"]:
        churches.set_logo(church["id"], None)
        object_storage.delete(church["logo_key"], local_dir=local_dir)
