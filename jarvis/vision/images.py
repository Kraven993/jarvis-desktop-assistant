"""Bounding an image before it is sent anywhere.

A screenshot arriving here is bytes of unknown provenance: a page chose what is on it,
and a page can be very large. So this module answers two questions and nothing else --
*is this actually an image of a format we accept*, and *is it small enough* -- and
refuses when the answer is no.

**Why there is no image library.** Resizing would need Pillow, and Pillow would be a new
dependency whose job is to decode hostile input. Decoding is where image libraries have
their vulnerabilities, and this phase does not need it: a viewport screenshot is already
1280x800, and dimensions can be read from the file *header* without decoding a single
pixel. So oversized images are **rejected** rather than resized, which the phase brief
allows and which removes the attack surface rather than adding one.

Headers are parsed defensively: every read is bounds-checked, and anything that does not
parse cleanly is refused rather than guessed at.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

#: Formats accepted, in the order the sniffer tries them. An allow-list rather than a
#: deny-list, and deliberately narrower than what Gemini accepts -- HEIC and HEIF are
#: valid to the API and produced by nothing in this system, so admitting them would be
#: surface for no capability.
SUPPORTED_MIME_TYPES = ("image/png", "image/jpeg", "image/webp")

#: Ceilings. Well below Google's own inline-request limit, because the binding
#: constraint here is not the API's tolerance -- it is that an image is billed by tile
#: and read by a model, and a screenshot of a page has no business being larger than a
#: large screen.
MAX_WIDTH = 3840
MAX_HEIGHT = 3840
MAX_PIXELS = 4_000_000
MAX_BYTES = 4 * 1024 * 1024
MAX_IMAGES_PER_REQUEST = 2


class ImageRefused(ValueError):
    """An image was rejected before anything looked at it. Carries the reason."""


@dataclass(frozen=True)
class BoundedImage:
    """An image that has passed every check, ready to attach to a request."""

    data: bytes
    mime_type: str
    width: int
    height: int
    label: str = "screenshot"

    @property
    def size_bytes(self) -> int:
        return len(self.data)

    @property
    def estimated_tokens(self) -> int:
        """Roughly what this will cost the model.

        Google documents 258 tokens for an image whose sides are both under 384px, and
        larger images tiled into 768x768 blocks at 258 tokens each. Approximate on
        purpose -- it is for reporting cost to a human, not for budgeting.
        """
        if self.width <= 384 and self.height <= 384:
            return 258
        tiles_wide = max(1, -(-self.width // 768))
        tiles_high = max(1, -(-self.height // 768))
        return tiles_wide * tiles_high * 258

    def describe(self) -> str:
        return (
            f"{self.label} ({self.width}x{self.height} {self.mime_type}, "
            f"{self.size_bytes // 1024} KB, ~{self.estimated_tokens} tokens)"
        )

    def __repr__(self) -> str:
        """Never let image bytes into a traceback."""
        return f"BoundedImage({self.describe()})"

    __str__ = __repr__


def sniff(data: bytes) -> tuple[str, int, int] | None:
    """Identify format and dimensions from the header. ``None`` if unrecognised.

    The *declared* type is never trusted -- a caller saying "image/png" over a zip is
    exactly the case this exists to catch, so the bytes decide.
    """
    for reader in (_png, _jpeg, _webp):
        result = reader(data)
        if result is not None:
            return result
    return None


def prepare(
    data: bytes,
    *,
    label: str = "screenshot",
    max_bytes: int = MAX_BYTES,
    max_pixels: int = MAX_PIXELS,
) -> BoundedImage:
    """Check an image against every bound. Raises :class:`ImageRefused` if it fails."""
    if not isinstance(data, bytes | bytearray):
        raise ImageRefused("that is not image data.")
    if not data:
        raise ImageRefused("the image is empty.")
    if len(data) > max_bytes:
        raise ImageRefused(
            f"the image is {len(data) // 1024} KB, over the {max_bytes // 1024} KB limit."
        )

    sniffed = sniff(bytes(data))
    if sniffed is None:
        raise ImageRefused(
            "that is not a PNG, JPEG or WebP image. JARVIS only sends image formats it "
            "can identify from the bytes themselves."
        )
    mime_type, width, height = sniffed

    if width <= 0 or height <= 0:
        raise ImageRefused("the image reports impossible dimensions.")
    if width > MAX_WIDTH or height > MAX_HEIGHT:
        raise ImageRefused(
            f"the image is {width}x{height}, over the {MAX_WIDTH}x{MAX_HEIGHT} limit."
        )
    if width * height > max_pixels:
        raise ImageRefused(
            f"the image is {width * height:,} pixels, over the {max_pixels:,} limit."
        )
    return BoundedImage(
        data=bytes(data), mime_type=mime_type, width=width, height=height, label=label
    )


# --- header readers ---------------------------------------------------------
# Each returns (mime, width, height) or None. Every offset is bounds-checked; a header
# that does not parse is a refusal, not an exception and not a guess.


def _png(data: bytes) -> tuple[str, int, int] | None:
    if len(data) < 24 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    # The IHDR chunk is mandatory and first: length, type, then width and height.
    if data[12:16] != b"IHDR":
        return None
    try:
        width, height = struct.unpack(">II", data[16:24])
    except struct.error:
        return None
    return "image/png", int(width), int(height)


def _jpeg(data: bytes) -> tuple[str, int, int] | None:
    if len(data) < 4 or not data.startswith(b"\xff\xd8"):
        return None
    # Walk the marker segments to the start-of-frame, which carries the dimensions.
    # Bounded by the data length, so a truncated or hostile file terminates rather
    # than looping.
    index = 2
    limit = len(data)
    while index + 9 < limit:
        if data[index] != 0xFF:
            index += 1
            continue
        marker = data[index + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            index += 2
            continue
        try:
            (segment_length,) = struct.unpack(">H", data[index + 2 : index + 4])
        except struct.error:
            return None
        # SOF0..SOF15, excluding the non-frame markers in that range.
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            try:
                height, width = struct.unpack(">HH", data[index + 5 : index + 9])
            except struct.error:
                return None
            return "image/jpeg", int(width), int(height)
        if segment_length < 2:
            return None
        index += 2 + segment_length
    return None


def _webp(data: bytes) -> tuple[str, int, int] | None:
    if len(data) < 30 or not data.startswith(b"RIFF") or data[8:12] != b"WEBP":
        return None
    chunk = data[12:16]
    try:
        if chunk == b"VP8X":
            # Extended: 24-bit little-endian, stored as one less than the real size.
            width = int.from_bytes(data[24:27], "little") + 1
            height = int.from_bytes(data[27:30], "little") + 1
            return "image/webp", width, height
        if chunk == b"VP8 ":
            width = int.from_bytes(data[26:28], "little") & 0x3FFF
            height = int.from_bytes(data[28:30], "little") & 0x3FFF
            return "image/webp", width, height
        if chunk == b"VP8L":
            bits = int.from_bytes(data[21:25], "little")
            width = (bits & 0x3FFF) + 1
            height = ((bits >> 14) & 0x3FFF) + 1
            return "image/webp", width, height
    except (IndexError, ValueError):
        return None
    return None
