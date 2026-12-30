#!/usr/bin/env python3
"""
Local Model Scanner
Scans a models directory (LM Studio, ComfyUI, Unsloth, HuggingFace cache...)
and returns grouped, metadata-rich model entries.

Design notes:
- GGUF metadata is read with a header-only parser (stops before the
  tensor-info array), which is ~20x faster than gguf.GGUFReader.
- Sharded files (-00001-of-00007) are grouped into a single model entry.
- Results are cached on disk keyed by (path, size, mtime_ns) so repeat
  scans are near-instant; only changed files are re-parsed.
"""

import argparse
import json
import os
import sys
import re
import struct
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

_CACHE_PATH = Path.home() / ".cache" / "local-model-scanner" / "cache.json"
_GGUF_CACHE: Dict[str, Dict[str, Any]] = {}

_SHARD_RE = re.compile(r"(\d+)\s*-?\s*of\s*-?\s*(\d+)", re.IGNORECASE)
_DIR_ROLES = (
    ("loras", "LoRA"), ("lora", "LoRA"),
    ("vae_approx", "VAE"), ("vae", "VAE"),
    ("controlnet", "ControlNet"),
    ("clip_vision", "CLIP Vision"),
    ("text_encoders", "Text Encoder"), ("text_encoder", "Text Encoder"),
    ("clip", "Text Encoder"),
    ("diffusion_models", "Diffusion Model"), ("unet", "Diffusion Model"),
    ("checkpoints", "Checkpoint"), ("checkpoint", "Checkpoint"),
    ("embeddings", "Embedding"), ("embedding", "Embedding"),
    ("upscale_models", "Upscaler"), ("latent_upscale_models", "Upscaler"),
    ("hypernetworks", "Hypernetwork"),
    ("audio_encoders", "Audio Encoder"),
    ("style_models", "Style Model"),
    ("gligen", "GLIGEN"), ("ipadapter", "IP-Adapter"),
)
_WEIGHT_SUFFIXES = (".gguf", ".safetensors", ".bin", ".ckpt", ".pth", ".pt")
_SKIP_PATH_PARTS = (
    "hub/blobs/", "hub/trees/", "hub/refs/", ".lock", ".dl-meta",
    ".transport.gguf", "cachedir.tag", "studio-main.json",
)

# GGUF metadata value types (spec order).
_GGUF_SCALAR = {
    0: ("B", 1), 1: ("b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("B", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}
_QUANT_TOKENS = (
    "IQ4_NL", "IQ4_XS", "IQ3_XL", "IQ3_XXS", "IQ3_S", "IQ2_XL", "IQ2_XXS",
    "Q8_0", "Q8_1", "Q6_K_M", "Q6_K_S", "Q6_K_L", "Q6_K", "Q5_K_M", "Q5_K_S",
    "Q5_K_L", "Q5_0", "Q5_1", "Q4_K_M", "Q4_K_S", "Q4_K_L", "Q4_K_XL",
    "Q4_K", "Q4_0", "Q4_1", "Q3_K_M", "Q3_K_S", "Q3_K_L", "Q3_K_XL",
    "Q3_K", "Q2_K_S", "Q2_K", "BF16", "F16", "F32",
)


def human_readable_size(size_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f}{unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f}PB"


def format_count(value: Any) -> Optional[str]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number >= 1e9:
        return f"{number / 1e9:.2f}B"
    if number >= 1e6:
        return f"{number / 1e6:.1f}M"
    if number >= 1e3:
        return f"{number / 1e3:.1f}K"
    return str(int(number))


def format_context(value: Any) -> Optional[str]:
    if not isinstance(value, int) or value <= 0:
        return None
    return f"{value:,} tokens"


# ---------------------------------------------------------------- GGUF ----

def _gguf_read_str(handle) -> str:
    length = struct.unpack("<Q", handle.read(8))[0]
    return handle.read(length).decode("utf-8", errors="replace")


def _gguf_read_value(handle, value_type: int) -> Any:
    if value_type == 8:  # STRING
        return _gguf_read_str(handle)
    if value_type == 9:  # ARRAY
        elem_type = struct.unpack("<I", handle.read(4))[0]
        count = struct.unpack("<Q", handle.read(8))[0]
        values = [_gguf_read_value(handle, elem_type) for _ in range(count)]
        return values if count <= 6 else f"<{count} values>"
    fmt, size = _GGUF_SCALAR[value_type]
    return struct.unpack(fmt, handle.read(size))[0]


def read_gguf_header(file_path: Path) -> Dict[str, Any]:
    """Read only the GGUF KV metadata header (memoized per path)."""
    cache_key = str(file_path)
    if cache_key in _GGUF_CACHE:
        return _GGUF_CACHE[cache_key]
    result: Dict[str, Any] = {"error": None}
    try:
        with open(file_path, "rb") as handle:
            if handle.read(4) != b"GGUF":
                result["error"] = "Invalid GGUF magic number"
                _GGUF_CACHE[cache_key] = result
                return result
            struct.unpack("<I", handle.read(4))  # version
            result["tensor_count"] = struct.unpack("<Q", handle.read(8))[0]
            kv_count = struct.unpack("<Q", handle.read(8))[0]
            metadata: Dict[str, Any] = {}
            for _ in range(kv_count):
                key = _gguf_read_str(handle)
                value_type = struct.unpack("<I", handle.read(4))[0]
                metadata[key] = _gguf_read_value(handle, value_type)
            result.update(metadata)
    except (OSError, struct.error, KeyError) as exc:
        result = {"error": str(exc)[:200]}
    _GGUF_CACHE[cache_key] = result
    return result


_TENSOR_NAMES_CACHE: Dict[str, List[str]] = {}


def read_gguf_tensor_names(file_path: Path) -> List[str]:
    """Read tensor names only (skips tensor data). Empty for shards that
    carry no tensor infos (e.g. the first shard of a split file)."""
    cache_key = str(file_path)
    if cache_key in _TENSOR_NAMES_CACHE:
        return _TENSOR_NAMES_CACHE[cache_key]
    names: List[str] = []
    try:
        with open(file_path, "rb") as handle:
            if handle.read(4) != b"GGUF":
                _TENSOR_NAMES_CACHE[cache_key] = names
                return names
            struct.unpack("<I", handle.read(4))
            tensor_count = struct.unpack("<Q", handle.read(8))[0]
            kv_count = struct.unpack("<Q", handle.read(8))[0]
            for _ in range(kv_count):
                _gguf_read_str(handle)
                value_type = struct.unpack("<I", handle.read(4))[0]
                _gguf_read_value(handle, value_type)
            for _ in range(tensor_count):
                names.append(_gguf_read_str(handle))
                n_dims = struct.unpack("<I", handle.read(4))[0]
                for _ in range(n_dims):
                    struct.unpack("<Q", handle.read(8))
                struct.unpack("<I", handle.read(4))  # tensor type
                struct.unpack("<Q", handle.read(8))  # offset
    except (OSError, struct.error, KeyError):
        names = []
    _TENSOR_NAMES_CACHE[cache_key] = names
    return names


def _shard_sibling_paths(file_path: Path) -> List[Path]:
    """All shards sharing this file's base name in the same directory."""
    match = re.match(r"^(.*?[-_])\d+(-\s*of\s*-\s*\d+)?(\.[^.]+)$", file_path.name, re.IGNORECASE)
    if not match:
        return [file_path]
    prefix, of_part, suffix = match.groups()
    pattern = re.compile(rf"^{re.escape(prefix)}\d+{re.escape(of_part or '')}{re.escape(suffix)}$", re.IGNORECASE)
    return sorted(p for p in file_path.parent.glob(f"{prefix}*{suffix}") if p.is_file() and pattern.match(p.name)) or [file_path]


# Diffusion-only tensor markers. Bare "patch_embed" is deliberately absent:
# vision encoders (qwen3vl etc.) use it too.
_DIFFUSION_TENSOR_MARKERS = (
    "adaln", "timestep", "time_embed", "diffusion_model.",
    "double_blocks", "single_blocks", "cap_embedder", "audio_patch_proj",
)


def _gguf_is_diffusion(file_path: Path, arch: str) -> bool:
    """Structural diffusion detection for GGUF files.

    Order: diffusion tensor-name markers in any shard, then the llama.cpp
    diffusion architecture registry. Never uses the filename.
    """
    lowered_arch = arch.lower()
    if lowered_arch in _GGUF_DIFFUSION_ARCHS:
        return True
    for sibling in _shard_sibling_paths(file_path):
        for name in read_gguf_tensor_names(sibling):
            lowered = name.lower()
            if any(marker in lowered for marker in _DIFFUSION_TENSOR_MARKERS):
                return True
    return False


def _quantization_name(file_type: Any) -> str:
    if file_type is None:
        return "unknown"
    try:
        from gguf.constants import LlamaFileType
        return LlamaFileType(int(file_type)).name.removeprefix("MOSTLY_").removeprefix("ALL_")
    except Exception:
        return str(file_type)


def _shard_number(file_path: Path) -> Optional[int]:
    match = _SHARD_RE.search(file_path.name)
    return int(match.group(1)) if match else None


def _first_shard_path(file_path: Path) -> Optional[Path]:
    match = re.match(r"^(.*?[-_])(\d+)(-\s*of\s*-\s*\d+)?(\.gguf)$", file_path.name, re.IGNORECASE)
    if not match or int(match.group(2)) <= 1:
        return None
    prefix, number, of_part, suffix = match.groups()
    candidate = file_path.parent / f"{prefix}{1:0{len(number)}d}{of_part or ''}{suffix}"
    if candidate != file_path and candidate.is_file():
        return candidate
    return None


def _summarize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in metadata.items():
        lowered = key.lower()
        if lowered.startswith("gguf.") or any(s in lowered for s in ("tokenizer", "chat_template")):
            continue
        if isinstance(value, str) and len(value) > 80:
            value = value[:77] + "..."
        out[key] = value
    return out


def _infer_from_filename(file_path: Path, info: Dict[str, Any]) -> Dict[str, Any]:
    name = file_path.name.upper()
    inferred = False
    if info.get("quantization") in (None, "unknown"):
        for token in _QUANT_TOKENS:
            if token in name:
                info["quantization"] = token
                inferred = True
                break
    if info.get("parameters") in (None, "N/A"):
        match = re.search(r"(\d+(?:\.\d+)?)\s*B\s*-?\s*A\s*(\d+(?:\.\d+)?)\s*B", name)
        if match:
            info["parameters"] = f"{match.group(1)}B-A{match.group(2)}B"
            inferred = True
        else:
            match = re.search(r"(?<!\d)(\d+(?:\.\d+)?)\s*B(?![\w-])", name)
            if match:
                info["parameters"] = f"{match.group(1)}B"
                inferred = True
    if info.get("architecture") in (None, "Unknown"):
        prefix = re.split(r"[-_]", file_path.stem, maxsplit=1)[0]
        if prefix.isalnum() and len(prefix) >= 3:
            info["architecture"] = prefix.upper()
            inferred = True
    if inferred:
        info["inferred_from_filename"] = True
    return info


def _pick(metadata: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if metadata.get(key) is not None:
            return metadata[key]
    return None


def parse_gguf_file(file_path: Path) -> Dict[str, Any]:
    """Build a metadata-rich info dict from a GGUF header."""
    header = read_gguf_header(file_path)
    if header.get("error"):
        return {"error": header["error"], "format": "GGUF", "name": file_path.name}

    md = {k: v for k, v in header.items() if k not in ("error", "tensor_count")}
    arch = str(md.get("general.architecture") or "unknown")
    file_type = md.get("general.file_type")
    general_type = md.get("general.type")
    size_label = md.get("general.size_label")
    parameter_count = md.get("general.parameter_count")

    params = format_count(parameter_count)
    if not params and isinstance(size_label, str) and size_label:
        params = size_label
    if not params:
        params = "N/A"

    # Architecture-specific fields.
    def arch_field(suffix: str) -> Any:
        return _pick(md, f"{arch}.{suffix}", f"llama.{suffix}")

    block_count = arch_field("block_count")
    context_length = arch_field("context_length")
    embedding_length = arch_field("embedding_length")
    feed_forward_length = arch_field("feed_forward_length")
    expert_count = arch_field("expert_count")
    expert_used_count = arch_field("expert_used_count")
    vocab_size = arch_field("vocab_size")
    head_count = arch_field("attention.head_count")
    head_count_kv = arch_field("attention.head_count_kv")
    rope_freq_base = arch_field("rope.freq_base")

    # mmproj (CLIP) vision fields.
    vision_block_count = md.get("clip.vision.block_count")
    vision_image_size = md.get("clip.vision.image_size")
    projection_dim = md.get("clip.vision.projection_dim")

    info: Dict[str, Any] = {
        "format": "GGUF",
        "architecture": arch.upper() if arch != "unknown" else "Unknown",
        "name": str(md.get("general.name") or file_path.stem),
        "basename": str(md.get("general.basename") or ""),
        "finetune": str(md.get("general.finetune") or ""),
        "quantization": _quantization_name(file_type),
        "quantization_version": md.get("general.quantization_version"),
        "parameters": params or "N/A",
        "context_length": context_length if isinstance(context_length, int) else "N/A",
        "tensor_count": header.get("tensor_count"),
        "general_type": str(general_type) if general_type else None,
        "license": str(md.get("general.license") or ""),
        "tags": md.get("general.tags") or [],
        "languages": md.get("general.languages") or [],
        "quantized_by": str(md.get("general.quantized_by") or ""),
        "repo_url": str(md.get("general.repo_url") or ""),
        "key_metadata": _summarize_metadata(md),
        "file_size": file_path.stat().st_size,
    }
    if isinstance(block_count, int):
        info["block_count"] = block_count
    if isinstance(embedding_length, int):
        info["embedding_length"] = embedding_length
    if isinstance(feed_forward_length, int):
        info["feed_forward_length"] = feed_forward_length
    if isinstance(expert_count, int):
        info["expert_count"] = expert_count
    if isinstance(expert_used_count, int):
        info["expert_used_count"] = expert_used_count
    if isinstance(vocab_size, int):
        info["vocab_size"] = vocab_size
    if isinstance(head_count, int):
        info["attention_head_count"] = head_count
    if isinstance(head_count_kv, int):
        info["attention_head_count_kv"] = head_count_kv
    if isinstance(rope_freq_base, (int, float)):
        info["rope_freq_base"] = rope_freq_base
    if isinstance(size_label, str) and size_label:
        info["size_label"] = size_label
    if isinstance(vision_block_count, int):
        info["vision_block_count"] = vision_block_count
    if isinstance(vision_image_size, int):
        info["vision_image_size"] = vision_image_size
    if isinstance(projection_dim, int):
        info["projection_dim"] = projection_dim
    info["is_diffusion_model"] = _gguf_is_diffusion(file_path, arch)

    # Continuation shards carry no general.* metadata: borrow from shard 1.
    if (info["architecture"] == "Unknown" or info["quantization"] == "unknown"
            or info["context_length"] == "N/A") and _shard_number(file_path):
        first = _first_shard_path(file_path)
        if first is not None:
            source = parse_gguf_file(first)
            for key in ("architecture", "name", "basename", "finetune", "quantization",
                        "parameters", "context_length", "license", "tags", "languages",
                        "quantized_by", "repo_url", "general_type", "size_label",
                        "block_count", "embedding_length", "feed_forward_length",
                        "expert_count", "expert_used_count", "vocab_size",
                        "attention_head_count", "attention_head_count_kv",
                        "rope_freq_base", "vision_block_count", "vision_image_size",
                        "projection_dim"):
                if source.get(key) not in (None, "", "Unknown", "unknown", "N/A", [], {}):
                    info[key] = source[key]
            if isinstance(source.get("key_metadata"), dict):
                merged = dict(source["key_metadata"])
                merged.update(info["key_metadata"])
                info["key_metadata"] = merged
            info["inherited_from_first_shard"] = True

    return _infer_from_filename(file_path, info)


# ------------------------------------------------------- configs / HF ----

def _load_json(path: Path, max_bytes: int = 20_000_000) -> Optional[Dict[str, Any]]:
    try:
        if not path.is_file() or path.stat().st_size > max_bytes:
            return None
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    return data if isinstance(data, dict) else None


def _nested_get(data: Dict[str, Any], key: str) -> Any:
    if key in data:
        return data[key]
    for nested_key in ("text_config", "llm_config", "language_config"):
        nested = data.get(nested_key)
        if isinstance(nested, dict) and key in nested:
            return nested[key]
    return None


def _quant_summary(value: Any) -> Optional[str]:
    if not isinstance(value, dict):
        return None
    bits, mode, group = value.get("bits"), value.get("mode"), value.get("group_size")
    parts = []
    if isinstance(bits, int):
        parts.append(f"{bits}-bit")
    if mode:
        parts.append(str(mode))
    if isinstance(group, int):
        parts.append(f"group {group}")
    return " ".join(parts) if parts else None


def _index_total_size(parent: Path) -> Optional[int]:
    data = _load_json(parent / "model.safetensors.index.json")
    if data:
        metadata = data.get("metadata")
        if isinstance(metadata, dict) and isinstance(metadata.get("total_size"), int):
            return metadata["total_size"]
    return None


def _hf_source(file_path: Path) -> Optional[Dict[str, str]]:
    for part in file_path.parts:
        if part.startswith("models--"):
            remainder = part[len("models--"):]
            if "--" in remainder:
                org, repo = remainder.split("--", 1)
                return {"org": org, "repo": repo, "hf_url": f"https://huggingface.co/{org}/{repo}"}
    return None


# transformers model_type taxonomy (official registry, not filenames).
_CONFIG_LLM_TYPES = {
    "llama", "llama4", "mistral", "mistral3", "mixtral", "gemma", "gemma2",
    "gemma3", "qwen", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "qwen4_moe",
    "glm", "glm4", "glm4_moe", "deepseek", "deepseek_v2", "deepseek_v3",
    "phi", "phi3", "phi4", "internlm", "internlm2", "olmo", "olmo2", "smollm",
    "falcon", "stablelm", "yi", "baichuan", "exaone", "llava", "qwen2_vl",
    "qwen3_vl", "mistral3_small", "nemo", "nemotron", "hunyuan", "dflash2",
}
_CONFIG_TEXT_ENCODER_TYPES = {"t5", "umt5", "clip", "siglip", "bert", "roberta"}
_CONFIG_DIFFUSION_TYPES = {
    "stable_diffusion", "stable_diffusion_xl", "stable_diffusion_3", "flux",
    "hunyuanvideo", "hunyuan_image", "wan", "zimage", "pixart", "auraflow",
}


def _config_category(model_type: Any) -> Optional[str]:
    if not isinstance(model_type, str):
        return None
    lowered = model_type.lower()
    if lowered in _CONFIG_LLM_TYPES:
        return "LLM"
    if lowered in _CONFIG_TEXT_ENCODER_TYPES:
        return "Text Encoder"
    if lowered in _CONFIG_DIFFUSION_TYPES:
        return "Diffusion Model"
    return None


def read_weight_config(model_path: Path) -> Tuple[List[str], Dict[str, Any]]:
    """Extract rich config data from the JSON files next to a weight file."""
    parent = model_path.parent
    names: List[str] = []
    details: Dict[str, Any] = {}
    for name in ("config.json", "configuration.json", "adapter_config.json", "model_index.json"):
        data = _load_json(parent / name)
        if not data:
            continue
        names.append(name)
        source = data.get("_name_or_path")
        if isinstance(source, str) and source:
            details["source"] = source
        architectures = _nested_get(data, "architectures")
        if isinstance(architectures, list) and architectures:
            details["architectures"] = ", ".join(str(a) for a in architectures[:3])
        for key in ("model_type", "hidden_size", "num_hidden_layers", "vocab_size",
                    "num_attention_heads", "num_key_value_heads",
                    "max_position_embeddings", "max_seq_len", "dtype", "torch_dtype"):
            value = _nested_get(data, key)
            if value not in (None, ""):
                details[key] = value
        config_category = _config_category(_nested_get(data, "model_type"))
        if config_category:
            details["config_category"] = config_category
        quant = _quant_summary(data.get("quantization")) or _quant_summary(data.get("quantization_config"))
        if quant:
            details["quantization"] = quant
        break
    total = _index_total_size(parent)
    if total:
        names.append("model.safetensors.index.json")
        details["total_size"] = human_readable_size(total)
    hf = _hf_source(model_path)
    if hf and "source" not in details:
        details["source"] = f"{hf['org']}/{hf['repo']}"
        details["hf_url"] = hf["hf_url"]
    return names, details


def _max_index(keys, pattern: str) -> Optional[int]:
    indexes = []
    for key in keys:
        match = re.match(pattern, key)
        if match:
            indexes.append(int(match.group(1)))
    return max(indexes) + 1 if indexes else None


def _first_shape(payload: Dict[str, Any], predicate) -> Optional[List[int]]:
    for key, value in payload.items():
        if predicate(key) and isinstance(value.get("shape"), list):
            return value["shape"]
    return None


def _classify_safetensors(keys: List[str]) -> Tuple[Optional[str], Optional[str]]:
    """Classify from tensor-name structure only (never the filename).

    Returns (category, architecture). Architecture is a family label
    derived from structural fingerprints.
    """
    key_set = set(keys)
    if any("lora_down" in k or "lora_A" in k or "lora_up" in k or "lora_B" in k for k in keys):
        return "LoRA", None
    if "decoder.conv_in.weight" in key_set or "decoder.conv1.weight" in key_set:
        return "VAE", None
    if any(k.startswith("encoder.block.") and "SelfAttention" in k for k in keys):
        return "Text Encoder", "T5"
    if any(k.startswith(("double_blocks.", "single_blocks.")) for k in keys):
        return "Diffusion Model", "Flux"
    if any(k.startswith(("cap_embedder.", "context_refiner.")) for k in keys):
        return "Diffusion Model", "Z-Image"
    if any("audio_patch_proj" in k or ".adaln" in k for k in keys):
        return "Diffusion Model", "MiniMax-H3"
    if any(k.startswith("blocks.") and ".cross_attn." in k for k in keys):
        return "Diffusion Model", "Wan"
    if any(k.startswith("diffusion_model.") for k in keys):
        return "Diffusion Model", None
    # Generic VAE: top-level encoder + decoder stacks (transformer blocks
    # inside them are fine). Diffusion models never have both.
    if (any(k.startswith("decoder.") for k in keys) and any(k.startswith("encoder.") for k in keys)
            and not any(k.startswith("model.layers.") or k.startswith("layers.") for k in keys)):
        return "VAE", None
    if any(k.startswith("model.layers.") or k.startswith("layers.") or ".layers." in k for k in keys):
        if any("lm_head" in k for k in keys):
            return "LLM", None
        return "Text Encoder", None  # encoder-only decoder stack, no LM head
    return None, None


def read_safetensors_info(file_path: Path, max_header: int = 1_500_000) -> Dict[str, Any]:
    try:
        with open(file_path, "rb") as handle:
            raw_len = handle.read(8)
            if len(raw_len) < 8:
                return {}
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len <= 0 or header_len > max_header:
                return {}
            payload = json.loads(handle.read(header_len))
    except (OSError, json.JSONDecodeError, UnicodeError, struct.error):
        return {}
    if not isinstance(payload, dict):
        return {}
    metadata = payload.pop("__metadata__", {})
    info: Dict[str, Any] = {"tensor_count": len(payload)}

    total_params = 0
    dtypes: set = set()
    for value in payload.values():
        shape = value.get("shape")
        if isinstance(shape, list):
            count = 1
            for dim in shape:
                count *= dim if isinstance(dim, int) else 1
            total_params += count
        if isinstance(value.get("dtype"), str):
            dtypes.add(value["dtype"])
    if total_params:
        info["parameters"] = format_count(total_params) or str(total_params)
    if dtypes:
        info["dtypes"] = ", ".join(sorted(dtypes))

    keys = list(payload)
    structure_category, architecture = _classify_safetensors(keys)
    if structure_category:
        info["structure_category"] = structure_category
    if architecture:
        info["architecture"] = architecture

    layers = _max_index(keys, r"^(?:[^.]+\.)?blocks\.(\d+)\.")
    if layers is None:
        layers = _max_index(keys, r"^(?:[^.]+\.)?layers\.(\d+)\.")
    if layers is None:
        layers = _max_index(keys, r"^encoder\.block\.(\d+)\.")
    if layers is None:
        layers = _max_index(keys, r"^model\.layers\.(\d+)\.")
    if layers:
        info["block_count"] = layers

    hidden = None
    for predicate in (
        lambda k: k.endswith("self_attn.q.weight"),
        lambda k: k.endswith("attention.qkv.weight"),
        lambda k: k.endswith("attn.qkv_proj.weight"),
        lambda k: k.endswith("SelfAttention.q.weight"),
        lambda k: k.endswith("mlp.gate_proj.weight"),
        lambda k: k == "model.embed_tokens.weight",
        lambda k: k == "encoder.embed_tokens.weight",
    ):
        shape = _first_shape(payload, predicate)
        if shape and len(shape) >= 2:
            hidden = shape[1]
            break
    if hidden:
        info["hidden_size"] = hidden

    # LoRA: rank from lora_down shape, alpha from .alpha tensors.
    rank_shape = _first_shape(payload, lambda k: ("lora_down" in k or "lora_A" in k) and k.endswith(".weight"))
    if rank_shape and rank_shape:
        info["lora_rank"] = rank_shape[0]
    # .alpha scalars live in the data section; read the first one directly.
    if "lora_rank" in info:
        try:
            with open(file_path, "rb") as handle:
                raw_len = struct.unpack("<Q", handle.read(8))[0]
                header_len = raw_len
                header = json.loads(handle.read(header_len))
                data_start = 8 + header_len
                for key, value in header.items():
                    if key.endswith(".alpha") and value.get("data_offsets"):
                        offset = data_start + value["data_offsets"][0]
                        handle.seek(offset)
                        info["lora_alpha"] = struct.unpack("<q", handle.read(8))[0]
                        break
        except (OSError, struct.error, KeyError):
            pass

    # VAE: latent channels are the input channels of decoder.conv1.
    decoder_shape = _first_shape(payload, lambda k: k == "decoder.conv1.weight")
    if decoder_shape and len(decoder_shape) >= 2:
        info["latent_channels"] = decoder_shape[1]

    if isinstance(metadata, dict):
        short = {k: str(v) for k, v in metadata.items() if k not in ("prompt", "workflow") and len(str(v)) <= 120}
        if short:
            info["metadata"] = short
    return info


def directory_role(file_path: Path) -> Optional[str]:
    parts = {part.lower() for part in file_path.parts}
    for dirname, role in _DIR_ROLES:
        if dirname in parts:
            return role
    name = file_path.name.lower()
    if "lora" in name:
        return "LoRA"
    if "vae" in name:
        return "VAE"
    return None


def is_weight_file(path: Path) -> bool:
    name = path.name.lower()
    if name.endswith(_WEIGHT_SUFFIXES):
        return True
    return name.endswith((".part", ".incomplete", ".download")) and any(
        token in name for token in _WEIGHT_SUFFIXES
    )


def is_partial(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith((".part", ".incomplete", ".download")) or ".part" in name


# llama.cpp diffusion architectures (upstream registry, not filenames).
_GGUF_DIFFUSION_ARCHS = {
    "hyvid", "hunyuanvideo", "hunyuanimage", "flux", "flux2", "wan", "zimage",
    "minimax", "sd3", "sdxl", "cosmos", "ltx", "longcat", "seedream",
    "qwenimage", "ernieimage", "kolors",
}


def _group_key(file_path: Path) -> Optional[str]:
    """Return a grouping key for sharded files, else None."""
    if is_partial(file_path):
        return None
    match = re.match(r"^(.*?[-_])\d+(-\s*of\s*-\s*\d+)?(\.[^.]+)$", file_path.name, re.IGNORECASE)
    if not match or _shard_number(file_path) is None:
        return None
    return f"{file_path.parent}::{match.group(1).lower()}::{match.group(3).lower()}"


def _shard_base_name(file_path: Path) -> str:
    match = re.match(r"^(.*?[-_])\d+(-\s*of\s*-\s*\d+)?(\.[^.]+)$", file_path.name, re.IGNORECASE)
    return f"{match.group(1).rstrip('-_')}{match.group(3)}" if match else file_path.name


# ----------------------------------------------------------- extraction ----

# Filenames that carry no identity of their own; use the parent folder instead.
_GENERIC_STEMS = {"model", "pytorch_model", "diffusion_pytorch_model"}


def display_name(file_path: Path) -> str:
    if file_path.stem.lower() in _GENERIC_STEMS:
        return file_path.parent.name
    return file_path.name


def extract_model_info(file_path: Path) -> Dict[str, Any]:
    stat = file_path.stat()
    info: Dict[str, Any] = {
        "path": str(file_path),
        "name": display_name(file_path),
        "size": stat.st_size,
        "size_hr": human_readable_size(stat.st_size),
        "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
        "extension": file_path.suffix.lower(),
        "parent_dir": file_path.parent.name,
        "type": "unknown",
        "category": "Model",
        "details": {},
    }
    if is_partial(file_path):
        info["type"] = "Partial Download"
        info["category"] = "Partial Download"
        return info

    if file_path.suffix.lower() == ".gguf":
        gguf_info = parse_gguf_file(file_path)
        info["details"] = gguf_info
        info["details"]["format"] = "GGUF"
        arch = str(gguf_info.get("architecture") or "")
        general_type = str(gguf_info.get("general_type") or "").lower()
        if "mmproj" in file_path.name.lower() or general_type in {"clip", "mmproj"} or arch.lower() == "clip":
            info["type"] = "Multimodal Projector"
            info["category"] = "Multimodal Projector"
            info["category_source"] = "metadata"
        elif gguf_info.get("is_diffusion_model"):
            # Structural: diffusion tensor markers / diffusion architecture
            # registry (hyvid, hunyuanvideo, flux, ...), never the filename.
            info["type"] = f"Diffusion Model - {arch}"
            info["category"] = "Diffusion Model"
            info["category_source"] = "tensor structure"
        elif arch and arch != "Unknown":
            info["type"] = f"LLM - {arch}"
            info["category"] = "LLM"
            info["category_source"] = "tensor structure"
        else:
            # Unknown architecture: don't guess LLM. Diffusion markers and
            # the arch registry already had their chance above.
            info["type"] = f"GGUF - {gguf_info.get('quantization', 'unk')}"
            info["category"] = "Unknown"
            info["category_source"] = "unknown"
        hf = _hf_source(file_path)
        if hf and not gguf_info.get("repo_url"):
            info["details"]["hf_url"] = hf["hf_url"]
        return info

    if file_path.suffix.lower() in {".safetensors", ".bin", ".ckpt", ".pth", ".pt"}:
        parts = {part.lower() for part in file_path.parts}
        is_mlx = "mlx" in parts or "mlx" in file_path.parent.name.lower()
        role = directory_role(file_path)
        configs, config_details = read_weight_config(file_path)
        if configs:
            info["configs"] = configs
        details: Dict[str, Any] = {}
        if file_path.suffix.lower() == ".safetensors":
            details.update(read_safetensors_info(file_path))
        details.update(config_details)
        details.setdefault("format", file_path.suffix.lstrip("."))
        info["details"] = details

        # Classification precedence: config taxonomy > tensor structure >
        # directory layout > unknown. Never the filename.
        if is_mlx:
            info["type"] = "LLM (MLX)"
            info["category"] = "LLM"
            info["category_source"] = "runtime (MLX)"
        elif details.get("config_category"):
            info["category"] = details["config_category"]
            info["category_source"] = "config model_type"
            info["type"] = info["category"] if not details.get("architectures") else f"{info['category']} - {details['model_type']}"
        elif role == "Text Encoder" and details.get("structure_category") == "LLM":
            # Full decoder models (with lm_head) stored in a text_encoders/
            # folder are used as prompt encoders, not chat models. The
            # folder's purpose wins over the generic lm_head heuristic.
            info["category"] = "Text Encoder"
            info["category_source"] = "directory layout"
            info["type"] = "Text Encoder"
        elif details.get("structure_category"):
            info["category"] = details["structure_category"]
            info["category_source"] = "tensor structure"
            info["type"] = info["category"] if not details.get("architecture") else f"{info['category']} - {details['architecture']}"
        elif role:
            info["category"] = role
            info["category_source"] = "directory layout"
            info["type"] = role
        else:
            info["category"] = "Model"
            info["category_source"] = "unknown"
            info["type"] = "Model"
        return info
    return info


def _merge_shard_group(members: List[Path]) -> Dict[str, Any]:
    """Parse only the first shard; report the group as one model."""
    members = sorted(members, key=lambda p: _shard_number(p) or 0)
    primary = members[0]
    entry = extract_model_info(primary)
    base_name = _shard_base_name(primary)
    # Generic shard names (model-00001-of-00012) identify the model by folder.
    entry["name"] = primary.parent.name if base_name.startswith("model.") else base_name
    entry["size"] = sum(p.stat().st_size for p in members)
    entry["size_hr"] = human_readable_size(entry["size"])
    entry["shard_count"] = len(members)
    entry["shards"] = [
        {"name": p.name, "size": p.stat().st_size, "size_hr": human_readable_size(p.stat().st_size),
         "path": str(p)}
        for p in members
    ]
    entry["paths"] = [str(p) for p in members]
    return entry


# ----------------------------------------------------------------- cache ----

def _load_cache() -> Dict[str, Any]:
    try:
        data = _load_json(_CACHE_PATH)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_cache(cache: Dict[str, Any]) -> None:
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_CACHE_PATH, "w", encoding="utf-8") as handle:
            json.dump(cache, handle, indent=1, default=str)
    except OSError:
        pass


def _fingerprint(path: Path) -> Tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def scan_directory(
    root_path: Path,
    progress: Optional[Callable[[int, int, str], None]] = None,
    use_cache: bool = True,
) -> List[Dict]:
    """Scan for model files, group shards, and return model entries."""
    root_path = Path(root_path)
    if not root_path.exists():
        print(f"Path {root_path} does not exist!")
        return []
    if progress is None:
        print(f"Scanning {root_path}...", file=sys.stderr)

    candidates: List[Path] = []
    for item in root_path.rglob("*"):
        if not item.is_file() or not is_weight_file(item):
            continue
        path_str, name = str(item).lower(), item.name.lower()
        try:
            size = item.stat().st_size
        except OSError:
            continue
        if any(skip in path_str for skip in _SKIP_PATH_PARTS):
            if not (name.endswith(".gguf") or (name.endswith(".safetensors") and size > 100_000)):
                continue
        if not is_partial(item) and not name.endswith(".gguf") and size < 100_000:
            continue
        candidates.append(item)

    cache: Dict[str, Any] = _load_cache() if use_cache else {}
    root_key = str(root_path)
    file_cache: Dict[str, Any] = cache.get(root_key, {}) if use_cache else {}
    dirty = not use_cache

    # Group shard files first; parse each group once.
    groups: Dict[str, List[Path]] = {}
    singles: List[Path] = []
    for item in candidates:
        key = _group_key(item)
        if key:
            groups.setdefault(key, []).append(item)
        else:
            singles.append(item)

    entries: List[Dict] = []
    units: List[Tuple[str, List[Path]]] = [("group", m) for m in groups.values()] + [("single", [p]) for p in singles]
    total = len(units)
    for index, (kind, members) in enumerate(units, start=1):
        if progress:
            progress(index, total, members[0].name)
        if kind == "group":
            cache_key = f"group::{_group_key(members[0])}"
            fingerprint = tuple(_fingerprint(p) for p in sorted(members, key=lambda p: _shard_number(p) or 0))
            cached = file_cache.get(cache_key)
            if cached and tuple(cached.get("fingerprint") or ()) == tuple(fingerprint):
                entries.append(cached["entry"])
                continue
            try:
                entry = _merge_shard_group(members)
            except OSError as exc:
                entry = _error_entry(members[0], exc)
            entries.append(entry)
            file_cache[cache_key] = {"fingerprint": list(fingerprint), "entry": entry}
            dirty = True
        else:
            path = members[0]
            fingerprint = _fingerprint(path)
            cached = file_cache.get(str(path))
            if cached and tuple(cached.get("fingerprint") or ()) == tuple(fingerprint):
                entries.append(cached["entry"])
                continue
            try:
                entry = extract_model_info(path)
            except OSError as exc:
                entry = _error_entry(path, exc)
            entries.append(entry)
            file_cache[str(path)] = {"fingerprint": list(fingerprint), "entry": entry}
            dirty = True

    if use_cache and dirty:
        cache[root_key] = file_cache
        _save_cache(cache)

    entries.sort(key=lambda model: (model["type"], model["name"]))
    return entries


def _error_entry(path: Path, exc: OSError) -> Dict[str, Any]:
    return {
        "path": str(path), "name": path.name, "size": 0, "size_hr": "0B",
        "modified": "", "extension": path.suffix.lower(),
        "parent_dir": path.parent.name, "type": "unknown", "category": "Unknown",
        "details": {"error": str(exc)[:200]},
    }


# ------------------------------------------------------------------- CLI ----

def print_summary(models: List[Dict], root_path: Path, limit: int = 50) -> None:
    if not RICH_AVAILABLE:
        print(f"\nFound {len(models)} models in {root_path}")
        for model in models[:20]:
            print(f"{model['type']:25} | {model['size_hr']:>8} | {model['name']}")
        if len(models) > 20:
            print(f"... and {len(models) - 20} more")
        return
    console = Console()
    type_count: Dict[str, int] = {}
    for model in models:
        type_count[model["type"]] = type_count.get(model["type"], 0) + 1
    console.print(Panel(
        f"[bold]Model Scanner Report[/bold]\n[cyan]{root_path}[/cyan]\n\nFound [bold]{len(models)}[/bold] models",
        title="Local AI Model Scanner"))
    table = Table(title="Model Types")
    table.add_column("Type", style="cyan")
    table.add_column("Count", justify="right")
    for name, count in sorted(type_count.items(), key=lambda kv: -kv[1]):
        table.add_row(name, str(count))
    console.print(table)
    console.print("\n[bold]Models:[/bold]")
    detail_table = Table(title="Models")
    detail_table.add_column("Type", style="green")
    detail_table.add_column("Name", style="yellow")
    detail_table.add_column("Size", justify="right")
    detail_table.add_column("Details", style="dim")
    shown = 0
    for model in models:
        if shown >= limit:
            break
        details_str = ""
        d = model.get("details", {}) if isinstance(model.get("details"), dict) else {}
        if d.get("error"):
            details_str = str(d["error"])[:35]
        elif d.get("architecture") and d.get("architecture") != "Unknown":
            details_str = f"{d['architecture']} {d.get('quantization', '')}".strip()
        elif d.get("model_type"):
            details_str = str(d["model_type"])
        elif d.get("quantization"):
            details_str = str(d["quantization"])
        if model.get("shard_count"):
            details_str = f"{details_str} [{model['shard_count']} files]".strip()
        detail_table.add_row(model["type"][:28], model["name"][:45], model["size_hr"], details_str[:40])
        shown += 1
    console.print(detail_table)
    if shown < len(models):
        console.print(f"\n[italic]Showing {shown} of {len(models)} models. Raise --limit to see more.[/italic]")
    console.print(f"\n[italic]Total models: {len(models)}[/italic]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local AI Model Scanner")
    parser.add_argument("path", nargs="?", default="/Users/prashant/work/models",
                        help="Path to scan (default: /Users/prashant/work/models)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show full details")
    parser.add_argument("--output", choices=["text", "json"], default="text")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--no-cache", action="store_true", help="Ignore the on-disk scan cache")
    args = parser.parse_args()

    models = scan_directory(Path(args.path), use_cache=not args.no_cache)
    if args.output == "json":
        print(json.dumps(models[:args.limit], indent=2, default=str))
        return
    print_summary(models, Path(args.path), limit=args.limit)
    if args.verbose:
        for model in models[:args.limit]:
            print("\n" + "=" * 80)
            print(f"FILE: {model['path']}")
            print(f"Type: {model['type']} | Size: {model['size_hr']}")
            print(f"Modified: {model.get('modified')}")
            if model.get("details"):
                import pprint
                pprint.pprint(model["details"], indent=2)


if __name__ == "__main__":
    main()
