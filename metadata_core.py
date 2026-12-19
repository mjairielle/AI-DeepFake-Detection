"""Pure JPEG structure and AI signature scanning helpers extracted from analyzers/metadata.py."""
import re
from typing import List, Tuple


def analyze_jpeg_structure(data: bytes, check_quant_tables: bool) -> Tuple[float, List[str]]:
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return 0.0, []

    pos = 2
    dqt_count = 0
    eoi_pos = None
    n = len(data)
    while pos + 1 < n:
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1
        if marker == 0xD9:  # EOI
            eoi_pos = pos
            break
        if marker == 0xDA:  # SOS
            eoi_idx = data.find(b"\xff\xd9", pos)
            eoi_pos = (eoi_idx + 2) if eoi_idx != -1 else n
            break
        if marker in (0x00, 0x01) or (0xD0 <= marker <= 0xD8):
            continue
        if pos + 2 > n:
            break
        seg_len = int.from_bytes(data[pos:pos + 2], "big")
        if seg_len < 2:
            break
        if marker == 0xDB:  # DQT
            dqt_count += 1
        pos += seg_len

    if eoi_pos is not None and b"\xff\xd8" in data[eoi_pos:]:
        return 0.6, ["multiple_jpeg_headers"]
    if check_quant_tables and dqt_count > 2:
        return 0.5, ["multiple_quantization_tables"]
    return 0.0, []


def scan_ai_signatures(
    blob: bytes,
    is_audio: bool,
    known_signatures: List[str],
) -> Tuple[float, List[str]]:
    text = blob.decode("utf-8", errors="ignore").lower()
    for sig in known_signatures:
        if sig == "rvc" and not is_audio:
            continue
        readable = sig.replace("_", " ").replace("-", " ")
        if len(sig) <= 4:
            if re.search(r'(?:^|[\s"\'<>{}\[\]=:])' + re.escape(sig) + r'(?:$|[\s"\'<>{}\[\]=:])', text):
                return 0.85, [f"ai_signature_found: {sig}"]
        else:
            if readable in text or sig in text:
                return 0.85, [f"ai_signature_found: {sig}"]
    return 0.0, []
# >>> rust-anything: metadata-core-rs is on. `rust-anything disable ./rust/metadata-core-rs` removes this block.
def _rust_anything_metadata_core_rs():
    import importlib, os, sys
    mode = os.environ.get("RUST_ANYTHING_MODE")
    if mode == "old" or os.environ.get("RUST_ANYTHING_UNIT_METADATA_CORE") == "original":
        return
    at = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "./rust/metadata-core-rs/python"))
    sys.path.insert(0, at)
    try:
        native = importlib.import_module("metadata_core_rs")
    except ImportError:
        if mode == "new":
            raise
        return
    finally:
        sys.path.remove(at)
    globals().update({name: getattr(native, name) for name in ["analyze_jpeg_structure", "scan_ai_signatures"]})


_rust_anything_metadata_core_rs()
del _rust_anything_metadata_core_rs
# <<< rust-anything: metadata-core-rs
