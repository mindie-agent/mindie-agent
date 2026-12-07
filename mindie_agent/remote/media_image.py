# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Lightweight pure-image magic sniffing, dimension parsing, and cross-platform degradation.

[Invariants]
- Zero external libraries required for magic sniffing & header dimension parsing (PNG, JPEG,
  WebP VP8/VP8L/VP8X, GIF, BMP, SVG).
- Hard security bounds: <= 32 MiB raw bytes AND width * height <= 50,000,000 pixels (anti-bomb).
- Zero-subprocess fast passthrough when region is None and max(width, height) <= max_edge (1568px).
- All external image scalers (macOS sips, ImageMagick) route strictly through
  `mindie_agent.core.api.run_owned` (never raw subprocess.*).
- Graceful degradation: if no local scaler is installed, region is None, and size <= 4 MiB,
  return original bytes with `degraded_warning="no_local_image_scaler"`.

[Timeouts & Locks]
- External scaler invocations bounded by monotonic Deadline (default 20s); temp files always cleaned.

[Side-Effect Policy]
- Zero disk writes on passthrough hot path; temporary scratch directory cleaned in finally on scale/crop.
"""

from __future__ import annotations

import importlib.util
import io
import os
import re
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mindie_agent.core.api import (
    Deadline,
    OutcomeState,
    PlatformKind,
    ProcessSpec,
    SubmissionState,
    current_platform,
    record_degraded,
    run_owned,
    which_native,
)
from mindie_agent.remote.api import (
    IMAGE_DEFAULT_MAX_EDGE,
    IMAGE_MAX_PIXELS,
    MAX_READ_BYTES_CAP,
    TIER_BYTES_THRESHOLD,
    ImageRegion,
    RemoteError,
)

__all__ = (
    "ImageMetadata",
    "RenderedImage",
    "inspect_image_bytes",
    "render_image",
    "sniff_image_magic",
)

INLINE_IMAGE_MAX_BYTES = 256 * 1024

ImageFormat = Literal["png", "jpeg", "webp", "gif", "bmp", "svg"]

_MIME_TO_FMT: dict[str, ImageFormat] = {
    "image/png": "png",
    "image/jpeg": "jpeg",
    "image/webp": "webp",
    "image/gif": "gif",
    "image/bmp": "bmp",
    "image/svg+xml": "svg",
}
_FMT_TO_EXT: dict[ImageFormat, str] = {
    "png": ".png",
    "jpeg": ".jpg",
    "webp": ".webp",
    "gif": ".gif",
    "bmp": ".bmp",
    "svg": ".svg",
}
_SVG_ATTR_RE = re.compile(r'\b(width|height)\s*=\s*["\']\s*(\d+(?:\.\d+)?)', re.IGNORECASE)
_SVG_VIEWBOX_RE = re.compile(
    r'\bviewBox\s*=\s*["\']\s*[-\d.]+\s+[-\d.]+\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*["\']',
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ImageMetadata:
    """Pure-header parsed image metadata (zero external dependencies)."""

    mime: str
    format: ImageFormat
    width: int | None
    height: int | None
    size_bytes: int


@dataclass(frozen=True, slots=True)
class RenderedImage:
    """Result of image inspection and optional resize/crop rendering."""

    data: bytes
    mime: str
    format: ImageFormat
    width: int | None
    height: int | None
    original_width: int | None
    original_height: int | None
    resized: bool
    cropped: bool
    backend: Literal["passthrough", "sips", "pillow", "imagemagick", "degraded_passthrough"]
    degraded_warning: str | None = None


def sniff_image_magic(head: bytes) -> str | None:
    """Identify image MIME type purely from leading magic bytes (PNG/JPEG/WebP/GIF/BMP/SVG)."""
    if len(head) >= 8 and head[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if len(head) >= 3 and head[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if len(head) >= 6 and head[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if len(head) >= 2 and head[:2] == b"BM":
        return "image/bmp"
    stripped = head.lstrip()
    if stripped.startswith(b"<svg") or (stripped.startswith(b"<?xml") and b"<svg" in stripped[:1024]):
        return "image/svg+xml"
    return None


def _parse_png_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 24 or data[12:16] != b"IHDR":
        raise RemoteError(
            "image_corrupt_header",
            "PNG header missing valid IHDR chunk",
            submission_state=SubmissionState.NOT_SENT,
        )
    w, h = struct.unpack(">II", data[16:24])
    if w <= 0 or h <= 0:
        raise RemoteError(
            "image_corrupt_header",
            f"PNG has non-positive dimensions: {w}x{h}",
            submission_state=SubmissionState.NOT_SENT,
        )
    return (w, h)


def _parse_gif_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 10:
        raise RemoteError(
            "image_corrupt_header",
            "GIF header truncated",
            submission_state=SubmissionState.NOT_SENT,
        )
    w, h = struct.unpack("<HH", data[6:10])
    if w <= 0 or h <= 0:
        raise RemoteError(
            "image_corrupt_header",
            f"GIF has non-positive dimensions: {w}x{h}",
            submission_state=SubmissionState.NOT_SENT,
        )
    return (w, h)


def _parse_bmp_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 26:
        raise RemoteError(
            "image_corrupt_header",
            "BMP DIB header truncated",
            submission_state=SubmissionState.NOT_SENT,
        )
    w, h = struct.unpack("<ii", data[18:26])
    w, h = abs(w), abs(h)
    if w <= 0 or h <= 0:
        raise RemoteError(
            "image_corrupt_header",
            f"BMP has non-positive dimensions: {w}x{h}",
            submission_state=SubmissionState.NOT_SENT,
        )
    return (w, h)


def _parse_jpeg_dimensions(data: bytes) -> tuple[int, int]:
    # Scan JPEG segments for SOF0..SOF3 / SOF5..SOF7 / SOF9..SOF11 / SOF13..SOF15
    sof_markers = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})
    i = 2
    n = len(data)
    while i < n:
        while i < n and data[i] != 0xFF:
            i += 1
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if i + 2 > n:
            break
        (seg_len,) = struct.unpack(">H", data[i : i + 2])
        if seg_len < 2 or i + seg_len > n:
            break
        if marker in sof_markers:
            if seg_len < 7:
                break
            h, w = struct.unpack(">HH", data[i + 3 : i + 7])
            if w <= 0 or h <= 0:
                raise RemoteError(
                    "image_corrupt_header",
                    f"JPEG has non-positive dimensions: {w}x{h}",
                    submission_state=SubmissionState.NOT_SENT,
                )
            return (w, h)
        i += seg_len
    raise RemoteError(
        "image_corrupt_header",
        "JPEG missing Start-Of-Frame (SOF) dimension marker",
        submission_state=SubmissionState.NOT_SENT,
    )


def _parse_webp_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 25:
        raise RemoteError(
            "image_corrupt_header",
            "WebP header truncated",
            submission_state=SubmissionState.NOT_SENT,
        )
    chunk_type = data[12:16]
    if chunk_type == b"VP8X":
        if len(data) < 30:
            raise RemoteError(
                "image_corrupt_header",
                "WebP VP8X header truncated",
                submission_state=SubmissionState.NOT_SENT,
            )
        w = 1 + int.from_bytes(data[24:27], "little")
        h = 1 + int.from_bytes(data[27:30], "little")
        return (w, h)
    if chunk_type == b"VP8 ":
        if len(data) < 30 or data[23:26] != b"\x9d\x01\x2a":
            raise RemoteError(
                "image_corrupt_header",
                "WebP VP8 keyframe sync bytes missing",
                submission_state=SubmissionState.NOT_SENT,
            )
        raw_w, raw_h = struct.unpack("<HH", data[26:30])
        return (raw_w & 0x3FFF, raw_h & 0x3FFF)
    if chunk_type == b"VP8L":
        if len(data) < 25 or data[20] != 0x2F:
            raise RemoteError(
                "image_corrupt_header",
                "WebP VP8L signature byte missing",
                submission_state=SubmissionState.NOT_SENT,
            )
        (bits,) = struct.unpack("<I", data[21:25])
        w = (bits & 0x3FFF) + 1
        h = ((bits >> 14) & 0x3FFF) + 1
        return (w, h)
    raise RemoteError(
        "image_corrupt_header",
        f"Unsupported WebP chunk header: {chunk_type!r}",
        submission_state=SubmissionState.NOT_SENT,
    )


def _parse_svg_dimensions(data: bytes) -> tuple[int | None, int | None]:
    head_text = data[:4096].decode("utf-8", errors="replace")
    m_svg = re.search(r"<svg\b[^>]*>", head_text, re.IGNORECASE | re.DOTALL)
    if not m_svg:
        return (None, None)
    tag = m_svg.group(0)
    dims: dict[str, int] = {}
    for k, v in _SVG_ATTR_RE.findall(tag):
        dims[k.lower()] = max(1, int(round(float(v))))
    if "width" in dims and "height" in dims:
        return (dims["width"], dims["height"])
    vb = _SVG_VIEWBOX_RE.search(tag)
    if vb:
        return (max(1, int(round(float(vb.group(1))))), max(1, int(round(float(vb.group(2))))))
    return (dims.get("width"), dims.get("height"))


def inspect_image_bytes(data: bytes) -> ImageMetadata:
    """Validate byte size, magic header, and pixel bomb limits with zero external libs."""
    size = len(data)
    if size > MAX_READ_BYTES_CAP:
        raise RemoteError(
            "image_too_large",
            f"Image payload ({size} bytes) exceeds 32 MiB safety ceiling",
            submission_state=SubmissionState.NOT_SENT,
            details={"size_bytes": size, "limit_bytes": MAX_READ_BYTES_CAP},
        )
    mime = sniff_image_magic(data[:1024])
    if mime is None:
        raise RemoteError(
            "unsupported_image_format",
            "Unrecognized image magic bytes (supported: PNG, JPEG, WebP, GIF, BMP, SVG)",
            submission_state=SubmissionState.NOT_SENT,
        )
    fmt = _MIME_TO_FMT[mime]
    width: int | None
    height: int | None
    if fmt == "png":
        width, height = _parse_png_dimensions(data)
    elif fmt == "jpeg":
        width, height = _parse_jpeg_dimensions(data)
    elif fmt == "gif":
        width, height = _parse_gif_dimensions(data)
    elif fmt == "webp":
        width, height = _parse_webp_dimensions(data)
    elif fmt == "bmp":
        width, height = _parse_bmp_dimensions(data)
    else:
        width, height = _parse_svg_dimensions(data)

    if width is not None and height is not None and (width * height) > IMAGE_MAX_PIXELS:
        raise RemoteError(
            "image_pixel_limit_exceeded",
            f"Image {width}x{height} ({width * height} px) exceeds {IMAGE_MAX_PIXELS} px limit",
            submission_state=SubmissionState.NOT_SENT,
            details={"width": width, "height": height, "max_pixels": IMAGE_MAX_PIXELS},
        )
    return ImageMetadata(mime=mime, format=fmt, width=width, height=height, size_bytes=size)


def _compute_target_size(
    orig_w: int,
    orig_h: int,
    max_edge: int,
    region: ImageRegion | None,
) -> tuple[int, int, int, int, int, int]:
    """Return (crop_x, crop_y, crop_w, crop_h, target_w, target_h)."""
    if region is not None:
        if region.x < 0 or region.y < 0 or region.width <= 0 or region.height <= 0:
            raise RemoteError(
                "invalid_image_region",
                f"Invalid crop region: {region}",
                submission_state=SubmissionState.NOT_SENT,
            )
        cx = min(region.x, max(0, orig_w - 1))
        cy = min(region.y, max(0, orig_h - 1))
        cw = min(region.width, orig_w - cx)
        ch = min(region.height, orig_h - cy)
        if cw <= 0 or ch <= 0:
            raise RemoteError(
                "invalid_image_region",
                f"Crop region {region} falls outside {orig_w}x{orig_h} bounds",
                submission_state=SubmissionState.NOT_SENT,
            )
    else:
        cx, cy, cw, ch = 0, 0, orig_w, orig_h

    longest = max(cw, ch)
    if longest > max_edge:
        scale = max_edge / float(longest)
        tw = max(1, int(round(cw * scale)))
        th = max(1, int(round(ch * scale)))
    else:
        tw, th = cw, ch
    return (cx, cy, cw, ch, tw, th)


def _verify_aspect_ratio(out_w: int, out_h: int, target_w: int, target_h: int) -> None:
    if out_w <= 0 or out_h <= 0 or target_w <= 0 or target_h <= 0:
        return
    err_px = abs((out_w / out_h) - (target_w / target_h)) * max(out_w, out_h)
    if err_px > 1.01:
        raise RemoteError(
            "image_aspect_ratio_drift",
            f"Scaled image {out_w}x{out_h} drifted >1.01px from target {target_w}x{target_h}",
            submission_state=SubmissionState.NOT_SENT,
            details={"out": [out_w, out_h], "target": [target_w, target_h], "err_px": err_px},
        )


def _scale_with_sips(
    data: bytes,
    fmt: ImageFormat,
    *,
    cx: int,
    cy: int,
    cw: int,
    ch: int,
    tw: int,
    th: int,
    cropped: bool,
    deadline: Deadline,
) -> bytes | None:
    if current_platform() is not PlatformKind.DARWIN:
        return None
    sips = "/usr/bin/sips"
    if not (os.path.isfile(sips) and os.access(sips, os.X_OK)):
        return None
    if fmt in ("svg", "webp"):
        # macOS sips does not reliably decode SVG/WebP across all versions
        return None
    ext = _FMT_TO_EXT[fmt]
    with tempfile.TemporaryDirectory(prefix="mindie-img-") as td:
        src_p = Path(td) / f"in{ext}"
        dst_p = Path(td) / "out.png"
        src_p.write_bytes(data)
        argv: list[str] = [sips]
        if cropped:
            argv.extend(["--cropOffset", str(cy), str(cx), "-c", str(ch), str(cw)])
        if tw != cw or th != ch:
            argv.extend(["-z", str(th), str(tw)])
        argv.extend(["-s", "format", "png", str(src_p), "--out", str(dst_p)])
        out = run_owned(ProcessSpec(argv=tuple(argv), deadline=deadline, max_capture_bytes=256 * 1024))
        if out.outcome is not OutcomeState.SUCCEEDED or not dst_p.is_file():
            return None
        return dst_p.read_bytes()


def _scale_with_pillow(
    data: bytes,
    *,
    cx: int,
    cy: int,
    cw: int,
    ch: int,
    tw: int,
    th: int,
    cropped: bool,
) -> bytes | None:
    if importlib.util.find_spec("PIL") is None:
        return None
    from PIL import Image  # type: ignore[import-not-found]

    with Image.open(io.BytesIO(data)) as img:
        work = img.crop((cx, cy, cx + cw, cy + ch)) if cropped else img
        if tw != cw or th != ch:
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 1)
            work = work.resize((tw, th), resample=resample)
        buf = io.BytesIO()
        work.save(buf, format="PNG")
        return buf.getvalue()


def _scale_with_imagemagick(
    data: bytes,
    fmt: ImageFormat,
    *,
    cx: int,
    cy: int,
    cw: int,
    ch: int,
    tw: int,
    th: int,
    cropped: bool,
    deadline: Deadline,
) -> bytes | None:
    magick_bin = which_native("magick") or which_native("convert")
    if magick_bin is None:
        return None
    ext = _FMT_TO_EXT[fmt]
    with tempfile.TemporaryDirectory(prefix="mindie-img-") as td:
        src_p = Path(td) / f"in{ext}"
        dst_p = Path(td) / "out.png"
        src_p.write_bytes(data)
        argv: list[str] = [str(magick_bin), str(src_p)]
        if cropped:
            argv.extend(["-crop", f"{cw}x{ch}+{cx}+{cy}", "+repage"])
        if tw != cw or th != ch:
            argv.extend(["-resize", f"{tw}x{th}!"])
        argv.append(str(dst_p))
        out = run_owned(ProcessSpec(argv=tuple(argv), deadline=deadline, max_capture_bytes=256 * 1024))
        if out.outcome is not OutcomeState.SUCCEEDED or not dst_p.is_file():
            return None
        return dst_p.read_bytes()


def render_image(
    data: bytes,
    *,
    max_edge: int = IMAGE_DEFAULT_MAX_EDGE,
    region: ImageRegion | None = None,
    deadline: Deadline | None = None,
    allow_sips: bool = True,
    allow_pillow: bool = True,
    allow_imagemagick: bool = True,
) -> RenderedImage:
    """Inspect and optionally crop/resize an image with zero-subprocess hot path & graceful degradation."""
    if max_edge <= 0:
        raise RemoteError(
            "invalid_max_edge",
            f"max_edge must be > 0, got {max_edge}",
            submission_state=SubmissionState.NOT_SENT,
        )
    meta = inspect_image_bytes(data)

    # Zero-subprocess passthrough when no crop needed and within max_edge (or vector SVG)
    if region is None and (
        meta.format == "svg"
        or meta.width is None
        or meta.height is None
        or max(meta.width, meta.height) <= max_edge
    ):
        return RenderedImage(
            data=data,
            mime=meta.mime,
            format=meta.format,
            width=meta.width,
            height=meta.height,
            original_width=meta.width,
            original_height=meta.height,
            resized=False,
            cropped=False,
            backend="passthrough",
        )

    if meta.format == "svg" or meta.width is None or meta.height is None:
        raise RemoteError(
            "image_transform_unsupported",
            f"Cannot crop/scale {meta.format} image without raster dimensions",
            submission_state=SubmissionState.NOT_SENT,
        )

    cx, cy, cw, ch, tw, th = _compute_target_size(meta.width, meta.height, max_edge, region)
    cropped = region is not None
    resized = (tw != cw) or (th != ch)
    budget = deadline if deadline is not None else Deadline.from_timeout(20.0)

    scaled_bytes: bytes | None = None
    backend: Literal["sips", "pillow", "imagemagick"] | None = None

    # 3-tier cross-platform scaler cascade: macOS sips -> Pillow -> ImageMagick
    if allow_sips:
        try:
            scaled_bytes = _scale_with_sips(
                data,
                meta.format,
                cx=cx,
                cy=cy,
                cw=cw,
                ch=ch,
                tw=tw,
                th=th,
                cropped=cropped,
                deadline=budget,
            )
            if scaled_bytes is not None:
                backend = "sips"
        except TimeoutError as exc:
            record_degraded("image_scale_sips_timeout", f"{exc}")
        except OSError as exc:
            record_degraded("image_scale_sips_failed", f"{type(exc).__name__}: {exc}")

    if scaled_bytes is None and allow_pillow:
        try:
            scaled_bytes = _scale_with_pillow(
                data,
                cx=cx,
                cy=cy,
                cw=cw,
                ch=ch,
                tw=tw,
                th=th,
                cropped=cropped,
            )
            if scaled_bytes is not None:
                backend = "pillow"
        except TimeoutError:
            raise
        except Exception as exc:
            record_degraded("image_scale_pillow_failed", f"{type(exc).__name__}: {exc}")

    if scaled_bytes is None and allow_imagemagick:
        try:
            scaled_bytes = _scale_with_imagemagick(
                data,
                meta.format,
                cx=cx,
                cy=cy,
                cw=cw,
                ch=ch,
                tw=tw,
                th=th,
                cropped=cropped,
                deadline=budget,
            )
            if scaled_bytes is not None:
                backend = "imagemagick"
        except TimeoutError as exc:
            record_degraded("image_scale_imagemagick_timeout", f"{exc}")
        except OSError as exc:
            record_degraded("image_scale_imagemagick_failed", f"{type(exc).__name__}: {exc}")

    if scaled_bytes is not None and backend is not None:
        out_meta = inspect_image_bytes(scaled_bytes)
        if out_meta.width is not None and out_meta.height is not None:
            _verify_aspect_ratio(out_meta.width, out_meta.height, tw, th)
        return RenderedImage(
            data=scaled_bytes,
            mime=out_meta.mime,
            format=out_meta.format,
            width=out_meta.width,
            height=out_meta.height,
            original_width=meta.width,
            original_height=meta.height,
            resized=resized,
            cropped=cropped,
            backend=backend,
        )

    # Graceful degradation when no scaler installed: passthrough if no crop and <= 4 MiB
    if not cropped and len(data) <= TIER_BYTES_THRESHOLD:
        return RenderedImage(
            data=data,
            mime=meta.mime,
            format=meta.format,
            width=meta.width,
            height=meta.height,
            original_width=meta.width,
            original_height=meta.height,
            resized=False,
            cropped=False,
            backend="degraded_passthrough",
            degraded_warning="no_local_image_scaler",
        )

    raise RemoteError(
        "image_scaler_unavailable",
        "No local image scaler (sips / Pillow / ImageMagick) available to crop or shrink >4 MiB image",
        submission_state=SubmissionState.NOT_SENT,
        details={
            "size_bytes": len(data),
            "cropped": cropped,
            "remediation": "Install Pillow (`pip install Pillow`) or ImageMagick (`magick`).",
        },
    )
