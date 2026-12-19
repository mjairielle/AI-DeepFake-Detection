"""
Deepfake Detection — Metadata Forensics Module
Analyzes file metadata: EXIF data, double compression markers,
and known AI generator signatures.
"""
import os
import logging
from typing import Tuple, List

import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS

from models import MetadataForensicsParams
import metadata_core

logger = logging.getLogger("deepfake_engine")


class MetadataAnalyzer:
    def __init__(self, params: MetadataForensicsParams):
        self.p = params

    def analyze(self, file_path: str) -> Tuple[float, List[str]]:
        flags = []
        scores = []
        ext = os.path.splitext(file_path)[1].lower()

        # EXIF check (images)
        if self.p.check_exif_integrity and ext in (".jpg", ".jpeg", ".png", ".tiff", ".webp"):
            exif_score, exif_flags = self._check_exif(file_path)
            scores.append(exif_score)
            flags.extend(exif_flags)

        # Double compression check
        if self.p.check_double_compression and ext in (".jpg", ".jpeg"):
            dc_score, dc_flags = self._double_compression(file_path)
            scores.append(dc_score)
            flags.extend(dc_flags)

        # AI generator signature scan
        if self.p.ai_generator_signature_db_enabled:
            sig_score, sig_flags = self._scan_signatures(file_path)
            scores.append(sig_score)
            flags.extend(sig_flags)

        if not scores:
            return 0.0, ["no_metadata_checks_applicable"]

        return float(np.mean(scores)), flags

    def _check_exif(self, path):
        flags = []
        try:
            with Image.open(path) as img:
                exif = img.getexif()
                if not exif:
                    flags.append("exif_data_missing")
                    return 0.4, flags

                exif_dict = {TAGS.get(k, k): v for k, v in exif.items()}

                if self.p.check_software_tag:
                    sw = str(exif_dict.get("Software", "")).lower()
                    ai_tools = ["stable diffusion", "midjourney", "dall-e",
                                "comfyui", "automatic1111", "invoke"]
                    for tool in ai_tools:
                        if tool in sw:
                            flags.append(f"ai_tool_in_exif: {tool}")
                            return 0.9, flags

                return 0.0, flags
        except Exception:
            flags.append("exif_read_error")
            return 0.3, flags

    def _double_compression(self, path):
        try:
            file_size = os.path.getsize(path)
            max_full_bytes = 8 * 1024 * 1024
            if file_size <= max_full_bytes:
                with open(path, "rb") as f:
                    data = f.read()
                return metadata_core.analyze_jpeg_structure(data, self.p.quantization_table_analysis)

            head_bytes = 2 * 1024 * 1024
            tail_bytes = 1 << 20
            with open(path, "rb") as f:
                head = f.read(head_bytes)
                score, flags = metadata_core.analyze_jpeg_structure(head, self.p.quantization_table_analysis)
                if "multiple_jpeg_headers" not in flags:
                    f.seek(max(0, file_size - tail_bytes))
                    tail = f.read(tail_bytes)
                    eoi_idx = tail.find(b"\xff\xd9")
                    if eoi_idx != -1 and b"\xff\xd8" in tail[eoi_idx + 2:]:
                        return 0.6, ["multiple_jpeg_headers"]
            return score, flags
        except Exception:
            return 0.0, ["jpeg_analysis_error"]

    def _scan_signatures(self, path):
        try:
            file_size = os.path.getsize(path)
            chunk_size = 1 << 20  # 1 MB
            with open(path, "rb") as f:
                head = f.read(min(file_size, chunk_size))
                tail = b""
                if file_size > chunk_size:
                    f.seek(max(chunk_size, file_size - chunk_size))
                    tail = f.read(chunk_size)
            is_audio = path.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.aac', '.m4a'))
            return metadata_core.scan_ai_signatures(head + b"\n" + tail, is_audio, self.p.known_signatures)
        except Exception:
            return 0.0, []
