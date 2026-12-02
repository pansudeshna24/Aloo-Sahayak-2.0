"""
Stable image preview for Streamlit upload widgets.

Images are embedded as data URIs instead of being registered through
Streamlit's media-file endpoint. This is useful when st.image previews
produce broken media URLs in the browser.

The original UploadedFile object is returned unchanged so callers can
still pass it to the CNN or Dynamic CoT API.
"""
from __future__ import annotations

import base64
import mimetypes
from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Tuple

import streamlit as st


def _read_image_bytes(image: Any) -> Tuple[Optional[bytes], Optional[str], str]:
    """Return (bytes, mime_type, filename) without consuming upload streams."""
    if image is None:
        return None, None, ""

    name = str(getattr(image, "name", "") or getattr(image, "filename", "") or "")
    mime = (
        getattr(image, "type", None)
        or getattr(image, "mime_type", None)
        or mimetypes.guess_type(name)[0]
    )

    if isinstance(image, (bytes, bytearray, memoryview)):
        data = bytes(image)
    elif isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            return None, mime, name or path.name
        data = path.read_bytes()
        name = name or path.name
    elif hasattr(image, "getvalue"):
        # Streamlit UploadedFile: getvalue() does not move the stream pointer.
        data = image.getvalue()
    elif hasattr(image, "read"):
        position = None
        try:
            if hasattr(image, "tell"):
                position = image.tell()
            if hasattr(image, "seek"):
                image.seek(0)
            data = image.read()
        finally:
            if position is not None and hasattr(image, "seek"):
                image.seek(position)
    else:
        # PIL image support.
        try:
            from PIL import Image
            if isinstance(image, Image.Image):
                buffer = BytesIO()
                image.save(buffer, format=image.format or "PNG")
                data = buffer.getvalue()
                mime = Image.MIME.get(image.format or "PNG", "image/png")
                name = name or "uploaded_image"
            else:
                return None, mime, name
        except ImportError:
            return None, mime, name

    if not data:
        return None, mime, name

    if not mime:
        mime = "image/png"
    if not str(mime).lower().startswith("image/"):
        mime = "image/png"

    return bytes(data), str(mime), name


def render_image_preview(
    image: Any = None,
    *,
    key: str = "image_preview",
    caption: str = "Selected image",
    show_details: bool = False,
    allow_remove: bool = False,
) -> Any:
    """
    Render an image without st.image's media endpoint.

    Returns the original image object (not the converted bytes), preserving
    compatibility with existing upload/API functions.
    """
    if image is None:
        st.info("No image selected.")
        return None

    data, mime, filename = _read_image_bytes(image)
    if not data:
        st.warning("The selected image is empty, unavailable, or unsupported.")
        return image

    encoded = base64.b64encode(data).decode("ascii")
    safe_caption = (
        str(caption)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    html = (
        '<div style="width:100%; margin:0.25rem 0 0.75rem 0;">'
        f'<img src="data:{mime};base64,{encoded}" '
        'style="display:block;max-width:100%;height:auto;'
        'max-height:460px;object-fit:contain;border-radius:10px;" '
        f'alt="{safe_caption}">'
        f'<div style="font-size:0.85rem;color:var(--text-color);'
        f'opacity:0.75;margin-top:0.35rem;">{safe_caption}</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)

    if show_details:
        st.caption(
            f"{filename or 'Uploaded image'} · {len(data):,} bytes · {mime}"
        )

    if allow_remove and st.button("Remove image", key=f"{key}_remove"):
        st.rerun()

    return image
