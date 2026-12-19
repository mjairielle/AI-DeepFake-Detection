"""
==============================================================================
  SECURITY MODULE — Hardened Protection for Deepfake Detection Engine
==============================================================================
  Guards against:
    1. Malicious file uploads (polyglots, executables, zip bombs, path traversal)
    2. Input injection (JSON, XSS, command injection via filenames/fields)
    3. Learning data poisoning (adversarial feedback, flooding)
    4. Rate limiting (per-IP throttling for all endpoints)
    5. Data integrity (HMAC signing for persistent learning data)
==============================================================================
"""

import hashlib, hmac, logging, os, time, threading
from collections import defaultdict
from typing import Dict, List, Tuple

import security_core

logger = logging.getLogger("security")

# ---------------------------------------------------------------------------
#  SECRET KEY — loaded from env or generated once per install
# ---------------------------------------------------------------------------
_KEY_PATH = os.path.join(os.path.dirname(__file__), "learning_data", ".hmac_key")


def _get_hmac_key() -> bytes:
    """Load HMAC key from HMAC_SECRET_KEY env var or persistent key file."""
    env_key = os.environ.get("HMAC_SECRET_KEY", "").strip()
    if env_key:
        try:
            return bytes.fromhex(env_key)
        except ValueError:
            return hashlib.sha256(env_key.encode("utf-8")).digest()

    os.makedirs(os.path.dirname(_KEY_PATH), exist_ok=True)
    if os.path.exists(_KEY_PATH):
        with open(_KEY_PATH, "rb") as f:
            return f.read()
    key = os.urandom(32)
    with open(_KEY_PATH, "wb") as f:
        f.write(key)
    return key


HMAC_KEY = _get_hmac_key()

# ---------------------------------------------------------------------------
#  1. FILE SANITIZER — Validates uploads before any processing
# ---------------------------------------------------------------------------

MAGIC_BYTES = security_core.MAGIC_BYTES
RIFF_SUBTYPES = security_core.RIFF_SUBTYPES
ISO_BMFF_EXTS = security_core.ISO_BMFF_EXTS
INTERMEDIATE_SAFE_TOKENS = security_core.INTERMEDIATE_SAFE_TOKENS
DANGEROUS_FILENAME_PATTERNS = security_core.DANGEROUS_FILENAME_PATTERNS
BLOCKED_EXTENSIONS = security_core.BLOCKED_EXTENSIONS


class FileSanitizer:
    """Validates uploaded files for safety before processing."""

    def __init__(self, max_size_mb: int = 500):
        self.max_size_bytes = max_size_mb * 1024 * 1024

    def validate(self, file_path: str, original_filename: str) -> Tuple[bool, str]:
        """
        Run all file safety checks sequentially (short-circuiting on first failure).
        Returns (is_safe, error_message).
        """
        steps = [
            lambda: security_core.check_filename_and_extension(original_filename),
            lambda: self._check_exists(file_path),
            lambda: self._check_size(file_path),
            lambda: self._check_magic_bytes(file_path, original_filename),
            lambda: self._check_zip_bomb(file_path),
        ]
        for check_fn in steps:
            is_safe, msg = check_fn()
            if not is_safe:
                logger.warning("File rejected [%s]: %s", original_filename, msg)
                return False, msg
        return True, "ok"

    def _check_exists(self, file_path: str) -> Tuple[bool, str]:
        if not os.path.isfile(file_path):
            return False, "File not found"
        return True, "ok"

    def _check_filename(self, filename: str) -> Tuple[bool, str]:
        return security_core.check_filename_and_extension(filename)

    def _check_extension(self, filename: str) -> Tuple[bool, str]:
        return security_core.check_filename_and_extension(filename)

    def _check_size(self, file_path: str) -> Tuple[bool, str]:
        """Enforce maximum file size."""
        size = os.path.getsize(file_path)
        if size > self.max_size_bytes:
            return False, f"File too large: {size / 1e6:.1f}MB (max {self.max_size_bytes / 1e6:.0f}MB)"
        if size == 0:
            return False, "Empty file"
        return True, "ok"

    def _check_magic_bytes(self, file_path: str, filename: str) -> Tuple[bool, str]:
        """Verify file magic bytes match declared extension and reject PE/ELF executables."""
        with open(file_path, "rb") as f:
            header = f.read(32)
        return security_core.check_header_safety(header, filename)

    def _check_not_executable(self, file_path: str) -> Tuple[bool, str]:
        """Detect PE/ELF executables regardless of extension."""
        with open(file_path, "rb") as f:
            header = f.read(4)
        return security_core.check_header_safety(header, "file.bin")

    def _check_zip_bomb(self, file_path: str) -> Tuple[bool, str]:
        """Detect potential zip bombs / decompression bombs."""
        size = os.path.getsize(file_path)
        ext = os.path.splitext(file_path)[1].lower()
        if ext in (".mp4", ".avi", ".mov", ".mkv", ".webm") and size < 100:
            return False, "Suspiciously small video file (possible bomb)"

        # Header-only image pixel dimension check (50 MP limit) to prevent image decompression bombs
        if ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"):
            try:
                from PIL import Image
                with Image.open(file_path) as img:
                    w, h = img.size
                    if w * h > 50_000_000:
                        return False, f"Image dimensions too large ({w}x{h} = {w * h:,} pixels; max 50,000,000)"
            except Exception:
                pass  # Corrupt images are handled downstream by detector
        return True, "ok"


# ---------------------------------------------------------------------------
#  2. INPUT VALIDATOR — Sanitizes JSON/string inputs
# ---------------------------------------------------------------------------

INJECTION_PATTERNS = security_core.INJECTION_PATTERNS
FIELD_MAX_LENGTHS = security_core.FIELD_MAX_LENGTHS
ALLOWED_VALUES = security_core.ALLOWED_VALUES


class InputValidator:
    """Validates and sanitizes all user-provided input."""

    @staticmethod
    def sanitize_string(value: str, field_name: str = "",
                        max_length: int = 500) -> Tuple[bool, str, str]:
        return security_core._sanitize_string(value, field_name, max_length)

    @staticmethod
    def validate_module_scores(scores: dict) -> Tuple[bool, dict, str]:
        return security_core._validate_module_scores(scores)

    @staticmethod
    def validate_flags(flags: list) -> Tuple[bool, list, str]:
        return security_core._validate_flags(flags)

    @staticmethod
    def validate_feedback_payload(data: dict) -> Tuple[bool, dict, str]:
        return security_core.validate_feedback_payload(data)


# ---------------------------------------------------------------------------
#  3. RATE LIMITER — Per-IP request throttling
# ---------------------------------------------------------------------------

class RateLimiter:
    """
    Token-bucket rate limiter with per-IP tracking.
    Different limits for different endpoint categories.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._buckets: Dict[str, Dict] = defaultdict(
            lambda: {"tokens": 0, "last_refill": 0.0}
        )
        # Configuration: (max_tokens, refill_rate_per_second)
        self.limits = {
            "analyze":  (10, 2.0),    # 10 burst, 2/sec sustained
            "feedback": (20, 1.0),    # 20 burst, 1/sec sustained
            "query":    (60, 10.0),   # 60 burst, 10/sec for GET endpoints
            "retrain":  (2,  0.1),    # 2 burst, 1 per 10 sec
        }

    def check(self, ip: str, category: str = "analyze") -> Tuple[bool, str]:
        """
        Check if request is allowed.
        Returns (allowed, error_message).
        """
        max_tokens, refill_rate = self.limits.get(category, (30, 5.0))
        bucket_key = f"{ip}:{category}"
        now = time.time()

        with self._lock:
            bucket = self._buckets[bucket_key]
            if bucket["last_refill"] == 0:
                bucket["tokens"] = max_tokens
                bucket["last_refill"] = now

            # Refill tokens
            elapsed = now - bucket["last_refill"]
            bucket["tokens"] = min(max_tokens,
                                   bucket["tokens"] + elapsed * refill_rate)
            bucket["last_refill"] = now

            if len(self._buckets) > 1000:
                stale = [k for k, v in self._buckets.items()
                         if now - v["last_refill"] > 3600]
                for k in stale:
                    del self._buckets[k]

            if bucket["tokens"] >= 1.0:
                bucket["tokens"] -= 1.0
                return True, "ok"

        return False, f"Rate limit exceeded for {category}. Try again shortly."

    def debit(self, ip: str, category: str, cost: float):
        """Deduct additional tokens (e.g., for multi-file batches)."""
        if cost <= 0:
            return
        max_tokens, _ = self.limits.get(category, (30, 5.0))
        bucket_key = f"{ip}:{category}"
        with self._lock:
            bucket = self._buckets[bucket_key]
            bucket["tokens"] = max(-float(max_tokens), bucket["tokens"] - cost)


# ---------------------------------------------------------------------------
#  4. DATA INTEGRITY — HMAC signing for learning data files
# ---------------------------------------------------------------------------

class DataIntegrity:
    """Signs and verifies learning data files to prevent tampering."""

    @staticmethod
    def compute_hmac(data: bytes) -> str:
        """Compute HMAC-SHA256 of data."""
        return hmac.new(HMAC_KEY, data, hashlib.sha256).hexdigest()

    @staticmethod
    def sign_file(file_path: str):
        """Write an HMAC signature file alongside the data file."""
        with open(file_path, "rb") as f:
            content = f.read()
        sig = DataIntegrity.compute_hmac(content)
        sig_path = file_path + ".sig"
        with open(sig_path, "w") as f:
            f.write(sig)

    @staticmethod
    def verify_file(file_path: str) -> bool:
        """Verify a data file against its HMAC signature."""
        sig_path = file_path + ".sig"
        if not os.path.exists(sig_path):
            return False
        with open(file_path, "rb") as f:
            content = f.read()
        with open(sig_path, "r") as f:
            stored_sig = f.read().strip()
        expected = DataIntegrity.compute_hmac(content)
        return hmac.compare_digest(stored_sig, expected)


# ---------------------------------------------------------------------------
#  5. FEEDBACK GUARD — Anti-poisoning for learning data
# ---------------------------------------------------------------------------

class FeedbackGuard:
    """
    Prevents learning data poisoning attacks:
      - Rate limits feedback per IP
      - Detects anomalous score distributions
      - Caps total feedback from a single source
      - Rejects scores that are statistically impossible
    """

    MAX_FEEDBACK_PER_IP_PER_HOUR = 50
    MAX_SCORE_DEVIATION = 3.0     # std devs from mean

    def __init__(self):
        self._lock = threading.Lock()
        self._ip_feedback_log: Dict[str, List[float]] = defaultdict(list)
        self._score_history: Dict[str, List[float]] = defaultdict(list)

    def check(self, ip: str, module_scores: Dict[str, float],
              corrected_verdict: str) -> Tuple[bool, str]:
        """
        Run anti-poisoning checks on a feedback submission.
        Returns (is_allowed, error_message).
        """
        # 1. Per-IP hourly limit
        ok, msg = self._check_ip_rate(ip)
        if not ok:
            return False, msg

        # 2. Score anomaly detection (per verdict class so authentic & deepfake don't clash)
        ok, msg = self._check_score_anomaly(module_scores, corrected_verdict)
        if not ok:
            return False, msg

        # 3. Record this submission
        self._record_submission(ip, module_scores, corrected_verdict)

        return True, "ok"

    def _check_ip_rate(self, ip: str) -> Tuple[bool, str]:
        now = time.time()
        one_hour_ago = now - 3600
        with self._lock:
            # Clean old entries for this IP
            recent = [t for t in self._ip_feedback_log[ip] if t > one_hour_ago]
            if len(self._ip_feedback_log) > 1000:
                stale_ips = [
                    k for k, times in self._ip_feedback_log.items()
                    if k != ip and all(t <= one_hour_ago for t in times)
                ]
                for k in stale_ips:
                    del self._ip_feedback_log[k]
            if len(recent) >= self.MAX_FEEDBACK_PER_IP_PER_HOUR:
                self._ip_feedback_log[ip] = recent
                return False, (
                    f"Feedback rate limit: max {self.MAX_FEEDBACK_PER_IP_PER_HOUR}/hour. "
                    "This prevents data poisoning attacks."
                )
            recent.append(now)
            self._ip_feedback_log[ip] = recent
        return True, "ok"

    def _check_score_anomaly(self, scores: Dict[str, float],
                             corrected_verdict: str = "") -> Tuple[bool, str]:
        """Reject scores that deviate wildly from historical distribution for the same verdict class."""
        import numpy as np
        with self._lock:
            snapshots = {
                module: list(self._score_history.get(f"{corrected_verdict}:{module}", []))
                for module in scores
            }
        for module, score in scores.items():
            history = snapshots.get(module, [])
            if len(history) < 10:
                continue  # Not enough history to judge
            mean = float(np.mean(history))
            std = float(np.std(history))
            if std < 0.01:
                continue
            z_score = abs(score - mean) / std
            if z_score > self.MAX_SCORE_DEVIATION:
                return False, (
                    f"Score for '{module}' is {z_score:.1f} std devs from mean. "
                    "Rejected as potential poisoning attempt."
                )
        return True, "ok"

    def _record_submission(self, ip: str, scores: Dict[str, float],
                           corrected_verdict: str = ""):
        with self._lock:
            for module, score in scores.items():
                key = f"{corrected_verdict}:{module}"
                self._score_history[key].append(score)
                # Keep last 500 per (verdict, module)
                if len(self._score_history[key]) > 500:
                    self._score_history[key] = self._score_history[key][-500:]


# ---------------------------------------------------------------------------
#  6. SECURITY HEADERS — Applied to all responses
# ---------------------------------------------------------------------------

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "X-XSS-Protection": "1; mode=block",
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data:; "
        "connect-src 'self'"
    ),
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Cache-Control": "no-store, no-cache, must-revalidate",
    "Pragma": "no-cache",
}


def apply_security_headers(response):
    """Flask after_request handler to set security headers."""
    for header, value in SECURITY_HEADERS.items():
        response.headers[header] = value
    return response


# ---------------------------------------------------------------------------
#  7. CONVENIENCE — Global instances
# ---------------------------------------------------------------------------

file_sanitizer = FileSanitizer()
input_validator = InputValidator()
rate_limiter = RateLimiter()
feedback_guard = FeedbackGuard()
