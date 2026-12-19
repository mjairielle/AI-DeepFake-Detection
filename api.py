import copy
import hmac
import os
import math
import threading
import time
import uuid
import logging
from dataclasses import asdict

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.middleware.proxy_fix import ProxyFix

from detector import DeepfakeDetector
from models import DeepfakeDetectionConfig
from media_utils import IMAGE_EXTS, VIDEO_EXTS, AUDIO_EXTS
from security import (
    file_sanitizer, input_validator, rate_limiter,
    feedback_guard, apply_security_headers
)
import security_core

logger = logging.getLogger("deepfake_engine.api")

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
for _entry in os.listdir(UPLOAD_DIR):
    if _entry == ".gitkeep":
        continue
    _orphan = os.path.join(UPLOAD_DIR, _entry)
    if os.path.isfile(_orphan):
        try:
            os.remove(_orphan)
        except OSError:
            pass

app = Flask(__name__, static_folder="static", static_url_path="/static")
if os.environ.get("TRUST_PROXY", "").lower() in {"1", "true", "yes"}:
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)

_cors_origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]
if _cors_origins:
    CORS(app, origins=_cors_origins)

@app.before_request
def check_rate_limit():
    ip = request.remote_addr or "127.0.0.1"
    
    category = "query"
    if request.path.startswith("/api/analyze"):
        category = "analyze"
    elif request.path == "/api/feedback":
        category = "feedback"
    elif request.path == "/api/learning/retrain":
        category = "retrain"
        
    allowed, msg = rate_limiter.check(ip, category)
    if not allowed:
        return jsonify({"error": msg}), 429

@app.after_request
def set_security_headers(response):
    return apply_security_headers(response)

detector = DeepfakeDetector()
_config_lock = threading.Lock()


def _sync_size_limits():
    limit_bytes = detector.config.max_file_size_mb * 1024 * 1024
    file_sanitizer.max_size_bytes = limit_bytes
    app.config["MAX_CONTENT_LENGTH"] = limit_bytes


_sync_size_limits()


@app.errorhandler(413)
def handle_request_too_large(_err):
    return jsonify({"error": f"File too large (max {detector.config.max_file_size_mb}MB)."}), 413

@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")

@app.route("/api/health", methods=["GET"])
def health():
    learning = detector.learner.get_learning_status()
    return jsonify({
        "status": "ok",
        "engine": "deepfake_detection_v2_adaptive",
        "learning": learning,
    })

MAX_BATCH_FILES = 20

_POSITIVE_INT_PARAMS = {
    "analysis_fps": (1, 60),
    "min_frames_required": (2, 300),
    "blending_edge_width_px": (1, 100),
    "sample_rate_hz": (1000, 96000),
    "n_mfcc": (1, 128),
    "max_file_size_mb": (1, 2000),
}

_ALLOWED_GLOBAL_CONFIG_KEYS = {
    "max_file_size_mb",
}


def _is_config_write_allowed() -> bool:
    admin_key = os.environ.get("ADMIN_API_KEY", "").strip()
    if admin_key:
        return hmac.compare_digest(request.headers.get("X-Admin-Key", ""), admin_key)
    if app.config.get("TESTING"):
        return True
    return os.environ.get("ALLOW_PUBLIC_CONFIG", "").lower() in {"1", "true", "yes"}


def _coerce_scalar(name: str, current_val, raw_val, key: str = ""):
    if isinstance(current_val, bool):
        return bool(raw_val) if isinstance(raw_val, bool) else str(raw_val).lower() == "true"
    if isinstance(current_val, int):
        if isinstance(raw_val, bool):
            raise ValueError(f"'{name}' must be an integer")
        fval = float(raw_val)
        if math.isnan(fval) or math.isinf(fval):
            raise ValueError(f"'{name}' must be finite")
        val = int(fval)
        bounds = _POSITIVE_INT_PARAMS.get(key or name)
        if bounds is not None:
            min_val, max_val = bounds
            if val < min_val or val > max_val:
                raise ValueError(f"'{name}' must be between {min_val} and {max_val}")
        return val
    if isinstance(current_val, float):
        if isinstance(raw_val, bool):
            raise ValueError(f"'{name}' must be a float")
        fval = float(raw_val)
        if math.isnan(fval) or math.isinf(fval):
            raise ValueError(f"'{name}' must be finite")
        return fval
    return str(raw_val)


def _apply_detector_config(new_cfg: DeepfakeDetectionConfig):
    with _config_lock:
        detector.config = new_cfg
        detector.facial.p = new_cfg.facial
        detector.temporal.p = new_cfg.temporal
        detector.audio.p = new_cfg.audio
        detector.gan.p = new_cfg.gan
        detector.metadata.p = new_cfg.metadata
        _sync_size_limits()


@app.route("/api/config", methods=["GET", "POST"])
def manage_config():
    """Return or update current detection configuration."""
    if request.method == "POST":
        if not _is_config_write_allowed():
            return jsonify({"error": "Configuration updates are disabled."}), 403
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or not data:
            return jsonify({"error": "JSON object body required."}), 400
        try:
            if data.get("_reset"):
                new_cfg = DeepfakeDetectionConfig()
                _apply_detector_config(new_cfg)
                return jsonify({"status": "reset", "config": asdict(new_cfg)})

            with _config_lock:
                candidate = copy.deepcopy(detector.config)

            for group, params in data.items():
                if group.startswith("_"):
                    continue
                if group in _ALLOWED_GLOBAL_CONFIG_KEYS:
                    val = _coerce_scalar(group, getattr(candidate, group), params)
                    setattr(candidate, group, val)
                    continue

                if hasattr(candidate, group) and isinstance(params, dict):
                    group_obj = getattr(candidate, group)
                    for key, val in params.items():
                        if key.startswith("_") or not hasattr(group_obj, key):
                            continue
                        current_val = getattr(group_obj, key)
                        if isinstance(current_val, tuple):
                            if not isinstance(val, (list, tuple)) or len(val) != len(current_val):
                                raise ValueError(f"'{group}.{key}' must be a {len(current_val)}-element sequence")
                            parsed = []
                            for item in val:
                                if isinstance(item, bool):
                                    raise ValueError(f"'{group}.{key}' elements must be numbers")
                                fi = float(item)
                                if math.isnan(fi) or math.isinf(fi):
                                    raise ValueError(f"'{group}.{key}' elements must be finite")
                                parsed.append(fi)
                            if key == "edge_response_sharpness_range" and not (0.0 < parsed[0] < parsed[1] < 1.0):
                                raise ValueError("edge_response_sharpness_range must satisfy 0 < lo < hi < 1")
                            val = tuple(parsed)
                        elif isinstance(current_val, dict):
                            if not isinstance(val, dict):
                                raise ValueError(f"'{group}.{key}' must be an object")
                            updated_dict = dict(current_val)
                            for dk, dv in val.items():
                                if isinstance(dv, bool):
                                    raise ValueError(f"'{group}.{key}.{dk}' must be a number")
                                fd = float(dv)
                                if math.isnan(fd) or math.isinf(fd):
                                    raise ValueError(f"'{group}.{key}.{dk}' must be finite")
                                if key.endswith("_weights") and fd < 0.0:
                                    raise ValueError(f"Weight '{dk}' must be >= 0")
                                updated_dict[dk] = fd
                            if key.endswith("_weights") and sum(updated_dict.values()) <= 0.0:
                                raise ValueError(f"'{group}.{key}' must sum to > 0")
                            val = updated_dict
                        else:
                            val = _coerce_scalar(f"{group}.{key}", current_val, val, key=key)
                        setattr(group_obj, key, val)

            sc = candidate.scoring
            if not (0.0 <= sc.authentic_max_score <= sc.suspicious_max_score <= 1.0):
                raise ValueError("Scoring thresholds must satisfy 0 <= authentic_max_score <= suspicious_max_score <= 1")
            if not (0.0 <= sc.min_confidence_for_verdict <= 1.0):
                raise ValueError("min_confidence_for_verdict must be between 0 and 1")

            _apply_detector_config(candidate)
            return jsonify({"status": "success", "config": asdict(candidate)})
        except Exception as e:
            return jsonify({"error": str(e)}), 400
    return jsonify({
        "config": asdict(detector.config),
        "write_enabled": _is_config_write_allowed(),
        "admin_key_required": bool(os.environ.get("ADMIN_API_KEY", "").strip()),
    })


_ALL_EXTS = IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS


def _process_upload(uploaded, include_supported: bool = False):
    """Validate, save, analyze, and always clean up one uploaded file."""
    filename = uploaded.filename or ""
    if not filename:
        return {"error": "Empty filename."}, 400

    ext = os.path.splitext(filename)[1].lower()
    if ext not in _ALL_EXTS:
        err = {"error": f"Unsupported format '{ext}'."}
        if include_supported:
            err["supported"] = sorted(_ALL_EXTS)
        return err, 400

    ok, msg = security_core.check_filename_and_extension(filename)
    if not ok:
        return {"error": msg}, 400

    save_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
    try:
        uploaded.save(save_path)
        is_safe, msg = file_sanitizer.validate(save_path, filename, check_filename=False)
        if not is_safe:
            return {"error": msg}, 400

        result = detector.analyze(save_path)
        payload = result.to_dict()
        payload["original_filename"] = filename
        logger.info("Result: %s  prob=%.2f  verdict=%s",
                     filename, result.deepfake_probability, result.verdict)
        return payload, 200
    except Exception:
        logger.exception("Analysis failed for %s", filename)
        return {"error": "Internal analysis error."}, 500
    finally:
        try:
            os.remove(save_path)
        except OSError:
            pass


@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error": "No file provided. Use 'file' field."}), 400
    payload, status = _process_upload(request.files["file"], include_supported=True)
    return jsonify(payload), status


@app.route("/api/analyze/batch", methods=["POST"])
def analyze_batch():
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files provided. Use 'files' field."}), 400
    if len(files) > MAX_BATCH_FILES:
        return jsonify({"error": f"Too many files in batch (max {MAX_BATCH_FILES})."}), 400

    if len(files) > 1:
        ip = request.remote_addr or "127.0.0.1"
        rate_limiter.debit(ip, "analyze", len(files) - 1)

    t0 = time.perf_counter()
    results = []
    for uploaded in files:
        payload, status = _process_upload(uploaded)
        if status != 200:
            payload = {"original_filename": uploaded.filename or "", "error": payload["error"]}
        results.append(payload)

    total_time_ms = round((time.perf_counter() - t0) * 1000, 1)
    return jsonify({"results": results, "total": len(results), "total_time_ms": total_time_ms})

@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Valid JSON body required."}), 400

    ok, sanitized, msg = input_validator.validate_feedback_payload(data)
    if not ok:
        return jsonify({"error": msg}), 400

    ip = request.remote_addr or "127.0.0.1"
    ok, msg = feedback_guard.check(ip, sanitized["module_scores"], sanitized["corrected_verdict"])
    if not ok:
        return jsonify({"error": msg}), 400

    result = detector.learner.submit_feedback(
        record_id=uuid.uuid4().hex,
        file_hash=sanitized["file_hash"],
        media_type=sanitized.get("media_type", "unknown"),
        original_verdict=sanitized["original_verdict"],
        corrected_verdict=sanitized["corrected_verdict"],
        module_scores=sanitized["module_scores"],
        flags=sanitized.get("flags", []),
        metadata={"manipulation_type": sanitized.get("manipulation_type", "unknown")},
    )
    if result.get("status") == "duplicate_feedback":
        return jsonify(result), 409
    return jsonify(result)

@app.route("/api/learning/status", methods=["GET"])
def learning_status():
    return jsonify(detector.learner.get_learning_status())

@app.route("/api/learning/retrain", methods=["POST"])
def force_retrain():
    if not _is_config_write_allowed():
        return jsonify({"error": "Retraining is disabled."}), 403
    result = detector.learner.force_retrain()
    return jsonify(result)
