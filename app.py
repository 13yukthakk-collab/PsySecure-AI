import base64
import html
import mimetypes
import re
import urllib.request
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, jsonify, request, send_from_directory

try:
    from bs4 import BeautifulSoup
except Exception:
    BeautifulSoup = None

try:
    from PIL import Image, ImageEnhance, ImageFilter
    import pytesseract
except Exception:
    Image = None
    ImageEnhance = None
    ImageFilter = None
    pytesseract = None

from agents import run_pipeline


app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
MAX_LINK_CHARS = 7000
MAX_IMAGE_BYTES = 4 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}


@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


def _clean_html(raw_html):
    if BeautifulSoup is not None:
        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        for selector in ["article", "main"]:
            node = soup.find(selector)
            if node:
                text = node.get_text(" ", strip=True)
                if len(text) > 250:
                    return re.sub(r"\s+", " ", text).strip()[:MAX_LINK_CHARS]
        text = soup.get_text(" ", strip=True)
        return re.sub(r"\s+", " ", text).strip()[:MAX_LINK_CHARS]

    text = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", raw_html)
    text = re.sub(r"(?is)<br\s*/?>", "\n", text)
    text = re.sub(r"(?is)</p>|</div>|</li>|</h[1-6]>", "\n", text)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_LINK_CHARS]


def _meta_value(raw_html, key, attr="property"):
    pattern = rf'<meta[^>]+{attr}=["\']{re.escape(key)}["\'][^>]+content=["\']([^"\']+)["\']'
    match = re.search(pattern, raw_html, flags=re.I)
    if match:
        return html.unescape(match.group(1)).strip()

    pattern = rf'<meta[^>]+content=["\']([^"\']+)["\'][^>]+{attr}=["\']{re.escape(key)}["\']'
    match = re.search(pattern, raw_html, flags=re.I)
    if match:
        return html.unescape(match.group(1)).strip()
    return ""


def _detect_platform(url):
    host = urlparse(url).netloc.lower()
    path = urlparse(url).path.lower()
    if "instagram.com" in host and "/reel" in path:
        return "Instagram reel"
    if "instagram.com" in host:
        return "Instagram post"
    if "substack.com" in host:
        return "Newsletter/Substack"
    if "beehiiv.com" in host:
        return "Newsletter/Beehiiv"
    if "mailchi.mp" in host or "list-manage.com" in host:
        return "Newsletter/Mailchimp"
    if "medium.com" in host:
        return "Article/Medium"
    if "youtube.com" in host or "youtu.be" in host:
        return "Video link"
    if "x.com" in host or "twitter.com" in host:
        return "Social post"
    return "Web page"


def _extract_metadata(raw_html, url, content_type):
    title_match = re.search(r"(?is)<title[^>]*>(.*?)</title>", raw_html)
    title = html.unescape(re.sub(r"\s+", " ", title_match.group(1)).strip()) if title_match else ""
    description = (
        _meta_value(raw_html, "og:description")
        or _meta_value(raw_html, "description", "name")
        or _meta_value(raw_html, "twitter:description", "name")
    )
    og_title = _meta_value(raw_html, "og:title") or _meta_value(raw_html, "twitter:title", "name")
    site_name = _meta_value(raw_html, "og:site_name")
    return {
        "url": url,
        "platform": _detect_platform(url),
        "title": og_title or title,
        "description": description,
        "site_name": site_name,
        "content_type": content_type,
    }


def _fetch_link_context(url):
    if not url:
        return "", {}

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Only http and https links are supported.")

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "PsySecureAI/1.0 (+local hackathon analyzer)",
            "Accept": "text/html,text/plain;q=0.9,*/*;q=0.4",
        },
    )
    with urllib.request.urlopen(req, timeout=12) as response:
        raw = response.read(1_000_000)
        content_type = response.headers.get("content-type", "")

    encoding = "utf-8"
    match = re.search(r"charset=([\w-]+)", content_type)
    if match:
        encoding = match.group(1)

    decoded = raw.decode(encoding, errors="ignore")
    metadata = _extract_metadata(decoded, url, content_type)
    if "text/html" in content_type or "<html" in decoded.lower():
        body_text = _clean_html(decoded)
        metadata_text = " ".join(
            value for value in [metadata.get("title"), metadata.get("description"), metadata.get("site_name")]
            if value
        )
        combined = f"{metadata_text}\n\n{body_text}".strip()
        return combined[:MAX_LINK_CHARS], metadata
    return decoded[:MAX_LINK_CHARS].strip(), metadata


def _ocr_image_text(image_bytes):
    if Image is None or pytesseract is None:
        return "", "OCR libraries are not installed."

    try:
        image = Image.open(BytesIO(image_bytes))
        image = image.convert("L")
        image = ImageEnhance.Contrast(image).enhance(1.8)
        image = image.filter(ImageFilter.SHARPEN)
        text = pytesseract.image_to_string(image)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return "", "OCR ran but did not detect readable text."
        return text[:MAX_LINK_CHARS], "OCR text extracted from uploaded image."
    except Exception as exc:
        return "", f"OCR unavailable: {exc}"


def _read_image(file_storage):
    if not file_storage or not file_storage.filename:
        return None

    image_bytes = file_storage.read()
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image is too large. Use an image smaller than 4 MB.")

    media_type = file_storage.mimetype or mimetypes.guess_type(file_storage.filename)[0]
    if media_type not in ALLOWED_IMAGE_TYPES:
        raise ValueError("Unsupported image type. Use JPG, PNG, GIF, or WEBP.")

    ocr_text, ocr_status = _ocr_image_text(image_bytes)

    return {
        "filename": file_storage.filename,
        "media_type": media_type,
        "data": base64.b64encode(image_bytes).decode("utf-8"),
        "extracted_text": ocr_text,
        "ocr_status": ocr_status,
    }


def _request_payload():
    if request.content_type and request.content_type.startswith("application/json"):
        data = request.get_json(silent=True) or {}
        text = (data.get("content") or data.get("text") or "").strip()
        link_url = (data.get("link") or data.get("url") or "").strip()
        image = data.get("image")
    else:
        text = (request.form.get("content") or request.form.get("text") or "").strip()
        link_url = (request.form.get("link") or request.form.get("url") or "").strip()
        image = _read_image(request.files.get("image"))

    link_text = ""
    link_error = ""
    link_metadata = {}
    if link_url:
        link_metadata = {"url": link_url, "platform": _detect_platform(link_url)}
        try:
            link_text, fetched_metadata = _fetch_link_context(link_url)
            link_metadata.update({key: value for key, value in fetched_metadata.items() if value})
        except Exception as exc:
            link_error = str(exc)

    return {
        "text": text,
        "link_url": link_url,
        "link_text": link_text,
        "link_metadata": link_metadata,
        "link_error": link_error,
        "image": image,
    }


def _has_content(payload):
    return bool(payload.get("text") or payload.get("link_url") or payload.get("link_text") or payload.get("image"))


@app.post("/analyze")
def analyze():
    try:
        payload = _request_payload()
        if not _has_content(payload):
            return jsonify(
                {
                    "error": True,
                    "message": payload.get("link_error") or "Provide text, a valid link, or an image.",
                }
            ), 400

        result = run_pipeline(payload)
        if isinstance(result.get("final"), dict) and result["final"].get("error"):
            return jsonify(
                {
                    "error": True,
                    "message": "AI analysis failed. Check ANTHROPIC_API_KEY and server logs.",
                }
            ), 502

        result["input"] = {
            "has_text": bool(payload.get("text")),
            "has_link": bool(payload.get("link_url")),
            "has_image": bool(payload.get("image")),
            "link_url": payload.get("link_url"),
            "link_metadata": payload.get("link_metadata"),
            "link_error": payload.get("link_error"),
            "image_ocr_status": (payload.get("image") or {}).get("ocr_status") if payload.get("image") else "",
            "image_ocr_text_found": bool((payload.get("image") or {}).get("extracted_text")),
        }
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": True, "message": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
