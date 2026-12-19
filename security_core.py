"""Pure validation helpers extracted from security.py for Rust porting."""
import os
import re
from typing import Dict, List, Tuple

MAGIC_BYTES = {
    ".jpg": [b"\xff\xd8\xff"],
    ".jpeg": [b"\xff\xd8\xff"],
    ".png": [b"\x89PNG\r\n\x1a\n"],
    ".webp": [b"RIFF"],
    ".bmp": [b"BM"],
    ".tiff": [b"II\x2a\x00", b"MM\x00\x2a"],
    ".mp4": [b"ftyp"],
    ".avi": [b"RIFF"],
    ".mov": [b"ftyp", b"moov", b"mdat", b"wide", b"free"],
    ".mkv": [b"\x1a\x45\xdf\xa3"],
    ".webm": [b"\x1a\x45\xdf\xa3"],
    ".wav": [b"RIFF"],
    ".mp3": [b"\xff\xfb", b"\xff\xf3", b"\xff\xf2", b"\xff\xfa", b"\xff\xe3", b"ID3"],
    ".flac": [b"fLaC"],
    ".ogg": [b"OggS"],
    ".aac": [b"\xff\xf1", b"\xff\xf9"],
    ".m4a": [b"ftyp"],
}

RIFF_SUBTYPES = {".webp": b"WEBP", ".avi": b"AVI ", ".wav": b"WAVE"}
ISO_BMFF_EXTS = {".mp4", ".mov", ".m4a"}
INTERMEDIATE_SAFE_TOKENS = {".com"}

DANGEROUS_FILENAME_PATTERNS = [
    r"\.\.",
    r"[/\\]",
    r"[\x00-\x1f]",
    r"[<>:\"|?*]",
    r"^(CON|PRN|AUX|NUL|COM\d|LPT\d)(\.|$)",
]

BLOCKED_EXTENSIONS = {
    ".exe", ".bat", ".cmd", ".com", ".msi", ".scr", ".pif",
    ".vbs", ".vbe", ".js", ".jse", ".wsf", ".wsh", ".ps1",
    ".py", ".sh", ".bash", ".php", ".asp", ".aspx", ".jsp",
    ".dll", ".sys", ".cpl", ".inf", ".reg",
}

INJECTION_PATTERNS = [
    r"<script[^>]*>",
    r"javascript\s*:",
    r"on\w+\s*=",
    r"(\b(union|select|insert|update|delete|drop|alter)\b.*\b(from|into|table|set)\b)",
    r";\s*(ls|cat|rm|wget|curl|nc|bash)\b",
    r"\$\(.*\)",
    r"`.*`",
    r"\{\{.*\}\}",
    r"%\{.*\}",
    r"__proto__",
    r"constructor\s*\[",
]

FIELD_MAX_LENGTHS = {
    "file_hash": 128,
    "media_type": 20,
    "original_verdict": 20,
    "corrected_verdict": 20,
    "manipulation_type": 50,
    "record_id": 64,
}

ALLOWED_VALUES = {
    "media_type": {"image", "video", "audio", "unknown"},
    "corrected_verdict": {"authentic", "deepfake"},
    "original_verdict": {"authentic", "suspicious", "deepfake", "inconclusive", "error"},
    "manipulation_type": {
        "face_swap", "face_reenactment", "lip_sync", "full_synthesis",
        "voice_clone", "text_to_speech", "background_manipulation",
        "attribute_editing", "unknown",
    },
}


def check_filename_and_extension(filename: str) -> Tuple[bool, str]:
    for pattern in DANGEROUS_FILENAME_PATTERNS:
        if re.search(pattern, filename, re.IGNORECASE):
            return False, f"Dangerous filename pattern: {pattern}"
    if len(filename) > 255:
        return False, "Filename too long (max 255 chars)"
    ext = os.path.splitext(filename)[1].lower()
    if ext in BLOCKED_EXTENSIONS:
        return False, f"Blocked file extension: {ext}"
    for part_ext in filename.lower().split(".")[1:-1]:
        token = f".{part_ext}"
        if token in BLOCKED_EXTENSIONS and token not in INTERMEDIATE_SAFE_TOKENS:
            return False, f"Blocked extension in filename: {token}"
    return True, "ok"


def check_header_safety(header: bytes, filename: str) -> Tuple[bool, str]:
    ext = os.path.splitext(filename)[1].lower()
    expected = MAGIC_BYTES.get(ext)
    if expected:
        if ext in ISO_BMFF_EXTS:
            if not (len(header) >= 8 and header[4:8] in expected):
                return False, f"File content does not match {ext} format (possible disguised file)"
        elif ext in RIFF_SUBTYPES:
            if not (len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == RIFF_SUBTYPES[ext]):
                return False, f"File content does not match {ext} format (possible disguised file)"
        elif not any(header[:len(m)] == m for m in expected):
            return False, f"File content does not match {ext} format (possible disguised file)"
    if header[:2] == b"MZ":
        return False, "File is a Windows executable (PE format)"
    if header[:4] == b"\x7fELF":
        return False, "File is a Linux executable (ELF format)"
    return True, "ok"


def _sanitize_string(value: object, field_name: str = "", max_length: int = 500) -> Tuple[bool, str, str]:
    if not isinstance(value, str):
        return False, "", f"Field '{field_name}' must be a string"
    max_len = FIELD_MAX_LENGTHS.get(field_name, max_length)
    if len(value) > max_len:
        return False, "", f"Field '{field_name}' exceeds max length {max_len}"
    if "\x00" in value:
        return False, "", f"Null bytes in field '{field_name}'"
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, value, re.IGNORECASE):
            return False, "", f"Potential injection in '{field_name}'"
    if field_name in ALLOWED_VALUES and value not in ALLOWED_VALUES[field_name]:
        allowed = ", ".join(sorted(ALLOWED_VALUES[field_name]))
        return False, "", f"Invalid value for '{field_name}'. Allowed: {allowed}"
    return True, re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", value), "ok"


def _validate_module_scores(scores: object) -> Tuple[bool, Dict[str, float], str]:
    if not isinstance(scores, dict):
        return False, {}, "module_scores must be a dict"
    if len(scores) > 20:
        return False, {}, "Too many module score entries (max 20)"
    sanitized: Dict[str, float] = {}
    for key, value in scores.items():
        if not isinstance(key, str) or len(key) > 50:
            return False, {}, f"Invalid module score key: {repr(key)}"
        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", key):
            return False, {}, f"Module key contains invalid characters: {key}"
        if isinstance(value, bool):
            return False, {}, f"Module score '{key}' must be a number, not boolean"
        try:
            fval = float(value)
        except (TypeError, ValueError):
            return False, {}, f"Module score '{key}' must be a number"
        if not (0.0 <= fval <= 1.0):
            return False, {}, f"Module score '{key}' must be between 0.0 and 1.0"
        sanitized[key] = round(fval, 6)
    return True, sanitized, "ok"


def _validate_flags(flags: object) -> Tuple[bool, List[str], str]:
    if not isinstance(flags, list):
        return False, [], "flags must be a list"
    if len(flags) > 50:
        return False, [], "Too many flags (max 50)"
    sanitized: List[str] = []
    for flag in flags:
        if not isinstance(flag, str):
            return False, [], "Each flag must be a string"
        if len(flag) > 100:
            return False, [], f"Flag too long: {flag[:20]}..."
        if not re.match(r"^[a-zA-Z0-9_:. -]+$", flag):
            return False, [], f"Flag contains invalid characters: {flag[:20]}..."
        sanitized.append(flag[:100])
    return True, sanitized, "ok"


def validate_feedback_payload(data: object) -> Tuple[bool, dict, str]:
    if not isinstance(data, dict):
        return False, {}, "Request body must be a JSON object"
    allowed_keys = {
        "file_hash", "media_type", "original_verdict",
        "corrected_verdict", "module_scores", "flags",
        "manipulation_type",
    }
    unknown = sorted(set(data.keys()) - allowed_keys)
    if unknown:
        return False, {}, f"Unknown fields: {unknown}"
    missing = [k for k in ("file_hash", "original_verdict", "corrected_verdict", "module_scores") if k not in data]
    if missing:
        return False, {}, f"Missing required fields: {missing}"

    sanitized: dict = {}
    for field in ("file_hash", "media_type", "original_verdict", "corrected_verdict", "manipulation_type"):
        if field in data:
            ok, val, err = _sanitize_string(data[field], field)
            if not ok:
                return False, {}, err
            if field == "file_hash" and not val.strip():
                return False, {}, "Field 'file_hash' cannot be empty"
            sanitized[field] = val

    ok, scores, err = _validate_module_scores(data["module_scores"])
    if not ok:
        return False, {}, err
    if not scores:
        return False, {}, "module_scores cannot be empty"
    sanitized["module_scores"] = scores

    if "flags" in data:
        ok, flags, err = _validate_flags(data["flags"])
        if not ok:
            return False, {}, err
        sanitized["flags"] = flags
    else:
        sanitized["flags"] = []
    return True, sanitized, "ok"
# >>> rust-anything: security-core-rs is on. `rust-anything disable ./rust/security-core-rs` removes this block.
def _rust_anything_security_core_rs():
    import importlib, os, sys
    mode = os.environ.get("RUST_ANYTHING_MODE")
    if mode == "old" or os.environ.get("RUST_ANYTHING_UNIT_SECURITY_CORE") == "original":
        return
    at = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "./rust/security-core-rs/python"))
    sys.path.insert(0, at)
    try:
        native = importlib.import_module("security_core_rs")
    except ImportError:
        if mode == "new":
            raise
        return
    finally:
        sys.path.remove(at)
    globals().update({name: getattr(native, name) for name in ["check_filename_and_extension", "check_header_safety", "validate_feedback_payload"]})


_rust_anything_security_core_rs()
del _rust_anything_security_core_rs
# <<< rust-anything: security-core-rs
