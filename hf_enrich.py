#!/usr/bin/env python3
"""Fetch and cache Hugging Face repo metadata for online enrichment.

Only used when a model has a known Hugging Face source (path
``models--org--repo``, ``repo_url``, or ``_name_or_path``). Results are
cached on disk for 7 days. No API key is required for public repos.
"""

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_CACHE_PATH = Path.home() / ".cache" / "local-model-scanner" / "hf.json"
_TTL_SECONDS = 7 * 24 * 3600
_API = "https://huggingface.co/api/models/{repo}?full=true"


def derive_hf_repo(model: Dict[str, Any]) -> Optional[str]:
    """Return 'org/repo' if it can be determined from the entry, else None."""
    details = model.get("details", {}) if isinstance(model.get("details"), dict) else {}
    for candidate in (details.get("repo_url"), details.get("hf_url"), details.get("source")):
        if isinstance(candidate, str) and candidate:
            match = re.search(r"huggingface\.co/([^/]+/[^/\s?]+)", candidate)
            if match:
                return match.group(1).rstrip("/")
            if re.match(r"^[\w.-]+/[\w.-]+$", candidate):
                return candidate
    for part in Path(model.get("path", "")).parts:
        if part.startswith("models--"):
            remainder = part[len("models--"):]
            if "--" in remainder:
                return remainder.replace("--", "/", 1)
    return None


def _load_cache() -> Dict[str, Any]:
    try:
        with open(_CACHE_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_cache(cache: Dict[str, Any]) -> None:
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_CACHE_PATH, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=1, default=str)
    except OSError:
        pass


def _parse(payload: Dict[str, Any]) -> Dict[str, Any]:
    card_data = payload.get("cardData") if isinstance(payload.get("cardData"), dict) else {}
    license_value = card_data.get("license") or payload.get("license")
    if isinstance(license_value, list):
        license_value = ", ".join(str(item) for item in license_value)
    description = (payload.get("description") or "").strip()
    if len(description) > 400:
        description = description[:397] + "..."
    return {
        "repo": payload.get("id", ""),
        "author": payload.get("author", ""),
        "downloads": payload.get("downloads"),
        "likes": payload.get("likes"),
        "created": str(payload.get("createdAt", ""))[:10],
        "last_modified": str(payload.get("lastModified", ""))[:10],
        "pipeline_tag": payload.get("pipeline_tag", ""),
        "library_name": payload.get("library_name", ""),
        "license": str(license_value) if license_value else "",
        "tags": [str(tag) for tag in (payload.get("tags") or [])[:12]],
        "description": description,
        "url": f"https://huggingface.co/{payload.get('id', '')}",
    }


# HF pipeline_tags that unambiguously identify a model family. Used only
# as a tiebreaker for models the local classifier left Unknown/Model.
_PIPELINE_DIFFUSION = {
    "text-to-image", "text-to-video", "image-to-video", "image-to-image",
    "unconditional-image-generation",
}
_PIPELINE_LLM = {
    "text-generation", "text2text-generation", "conversational",
    "image-text-to-text", "summarization", "translation",
    "question-answering", "text-classification", "token-classification",
    "fill-mask", "zero-shot-classification",
}
_PIPELINE_TEXT_ENCODER = {"text-embeddings", "feature-extraction", "sentence-similarity"}


def pipeline_category(pipeline_tag: Any) -> Optional[str]:
    if not isinstance(pipeline_tag, str):
        return None
    tag = pipeline_tag.strip().lower()
    if tag in _PIPELINE_DIFFUSION:
        return "Diffusion Model"
    if tag in _PIPELINE_LLM:
        return "LLM"
    if tag in _PIPELINE_TEXT_ENCODER:
        return "Text Encoder"
    return None


def fetch_hf_info(repo: str, timeout: int = 8) -> Dict[str, Any]:
    """Fetch repo metadata from the HF API (raises on network/HTTP errors)."""
    request = urllib.request.Request(
        _API.format(repo=repo), headers={"User-Agent": "local-model-scanner"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    return _parse(payload)


def get_hf_info(repo: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Return (info, error). Uses the on-disk cache when fresh."""
    cache = _load_cache()
    cached = cache.get(repo)
    if cached and time.time() - cached.get("fetched_at", 0) < _TTL_SECONDS:
        return cached.get("info"), None
    try:
        info = fetch_hf_info(repo)
    except urllib.error.HTTPError as exc:
        return None, f"Hugging Face API returned HTTP {exc.code}"
    except Exception as exc:  # network errors, timeouts, JSON errors
        return None, f"{type(exc).__name__}: {exc}"
    cache[repo] = {"fetched_at": time.time(), "info": info}
    _save_cache(cache)
    return info, None
