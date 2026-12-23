"""
Opens photos, whatever format they come in.

Every place that reads a photo uses open_photo, so they all accept the same
formats: JPEG, PNG, HEIC and HEIF (iPhone), AVIF, WebP, TIFF, BMP, GIF, PSD
and the raw files most cameras make (DNG, CR2, CR3, NEF, ARW and so on).
Guests are always sent JPEG, because it opens on every phone and computer.
"""
import logging
from io import BytesIO

import pillow_heif
from PIL import Image, ImageCms, ImageOps

logger = logging.getLogger(__name__)

pillow_heif.register_heif_opener()
pillow_heif.register_avif_opener()

RAW_EXTENSIONS = (
    ".3fr", ".arw", ".cr2", ".cr3", ".crw", ".dng", ".erf", ".iiq", ".kdc", ".mef", ".mos", ".mrw",
    ".nef", ".nrw", ".orf", ".pef", ".raf", ".raw", ".rw2", ".rwl", ".sr2", ".srf", ".srw", ".x3f",
)
PHOTO_EXTENSIONS = (
    ".jpg", ".jpeg", ".jfif", ".png", ".heic", ".heif", ".hif", ".avif", ".webp", ".tif", ".tiff", ".bmp", ".gif",
    ".psd", *RAW_EXTENSIONS,
)

_JPEG = b"\xff\xd8\xff"
# Many raw files look like a TIFF whose only picture is a tiny preview, so
# files that start like this are tried as raw first.
_TIFF_LIKE = (b"II*\x00", b"MM\x00*")

_ORIENTATION = 0x0112
# How a raw file says the camera was held.
_RAW_TURNS = {3: Image.Transpose.ROTATE_180, 5: Image.Transpose.ROTATE_90, 6: Image.Transpose.ROTATE_270}


def _open_raw(data: bytes) -> Image.Image | None:
    """A camera's raw file, or None if this isn't one."""
    import rawpy

    try:
        raw = rawpy.imread(BytesIO(data))
    except rawpy.LibRawError:
        return None
    with raw:
        try:
            preview = raw.extract_thumb()
            if preview.format == rawpy.ThumbFormat.JPEG:
                img = Image.open(BytesIO(preview.data))
                # The camera's own finished JPEG, unless it's only an icon.
                if max(img.size) >= 1600:
                    if img.getexif().get(_ORIENTATION) is None and raw.sizes.flip in _RAW_TURNS:
                        img = img.transpose(_RAW_TURNS[raw.sizes.flip])
                    return img
        except rawpy.LibRawError:
            pass
        return Image.fromarray(raw.postprocess(use_camera_wb=True, half_size=max(raw.sizes[2:4]) >= 3200))


def _open(data: bytes) -> Image.Image:
    if data.startswith(_TIFF_LIKE):
        return _open_raw(data) or Image.open(BytesIO(data))
    try:
        return Image.open(BytesIO(data))
    except Exception:
        img = _open_raw(data)
        if img is None:
            raise
        return img


def _to_rgb(img: Image.Image) -> Image.Image:
    if img.mode.startswith(("I", "F")):
        # 16-bit greys: spread over the range they use, or they'd turn white.
        img = ImageOps.autocontrast(_grey_to_8_bit(img))
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        img = img.convert("RGBA")
        flat = Image.new("RGB", img.size, "white")
        flat.paste(img, mask=img.getchannel("A"))
        return flat
    return img.convert("RGB")


def _grey_to_8_bit(img: Image.Image) -> Image.Image:
    low, high = img.getextrema()
    scale = 255 / (high - low) if high > low else 0
    return img.convert("F").point(lambda v: v * scale - low * scale).convert("L")


def _match_screen_colours(img: Image.Image, profile: bytes | None) -> Image.Image:
    """iPhones save in a wider range of colours, which looks washed out once
    the profile that says so is dropped."""
    if not profile:
        return img
    try:
        source = ImageCms.ImageCmsProfile(BytesIO(profile))
        return ImageCms.profileToProfile(img, source, ImageCms.createProfile("sRGB"), outputMode="RGB")
    except (ImageCms.PyCMSError, OSError, ValueError):
        return img  # a profile for another kind of image, such as print


def open_photo(
    data: bytes, max_size: int | None = None, colours: bool = True, small_read: bool = False
) -> Image.Image:
    """The photo as RGB, the right way up, no bigger than max_size on its
    longest side. Raises if it isn't a photo. Finding faces doesn't need
    exact colours, so it passes colours=False to save time. small_read opens
    a big JPEG at a reduced size, which takes a fraction of the memory; it's
    for pictures people look at, not for finding faces."""
    img = _open(data)
    if small_read and max_size and img.format == "JPEG":
        # Still at least twice the size asked for, so it stays sharp.
        img.draft("RGB", (max_size * 2, max_size * 2))
    img = ImageOps.exif_transpose(img)
    profile = img.info.get("icc_profile") if colours else None
    img = _to_rgb(img)
    if max_size and max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    return _match_screen_colours(img, profile)


def to_jpeg(data: bytes) -> bytes:
    """The same photo as a full-size JPEG. One that is already a JPEG is
    returned untouched."""
    if data.startswith(_JPEG):
        return data
    buf = BytesIO()
    open_photo(data).save(buf, format="JPEG", quality=92)
    return buf.getvalue()
