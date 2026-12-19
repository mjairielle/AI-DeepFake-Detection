"""
Regression tests for edge cases across models, analyzers, detector,
media_utils, security, learning_engine, and Flask API endpoints.
"""
import io
import json
import math
import os
import tempfile
import wave

import cv2
import numpy as np
import pytest
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import api as api_mod
import learning_engine.classifier as le_clf
import learning_engine.db as le_db
import security as sec_mod
from analyzers import AudioAnalyzer, FacialAnalyzer, MetadataAnalyzer, TemporalAnalyzer
from detector import DeepfakeDetector
from learning_engine import (
    AdaptiveClassifier,
    AdaptiveThresholds,
    FeedbackRecord,
    FeedbackStore,
    LearningEngine,
    PatternMemory,
)
from media_utils import extract_frames
from models import (
    AudioAnalysisParams,
    DeepfakeDetectionConfig,
    FacialAnalysisParams,
    MediaType,
    MetadataForensicsParams,
    TemporalAnalysisParams,
)
from security import FeedbackGuard, FileSanitizer, InputValidator


@pytest.fixture
def isolated_db(monkeypatch, tmp_path):
    db_path = tmp_path / "edge_test.db"
    engine = create_engine(f"sqlite:///{db_path}")
    le_db.Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    monkeypatch.setattr(le_db, "SessionLocal", Session)
    monkeypatch.setattr(le_clf, "DATA_DIR", str(tmp_path))
    yield Session, tmp_path
    le_db.Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client():
    api_mod.app.config["TESTING"] = True
    with api_mod.app.test_client() as c:
        yield c
    # Always restore default config after API tests
    c_reset = api_mod.app.test_client()
    c_reset.post("/api/config", json={"_reset": True}, environ_base={"REMOTE_ADDR": "127.0.99.1"})


# --- Models ---

def test_config_from_json_preserves_globals_and_tuple():
    cfg = DeepfakeDetectionConfig(max_file_size_mb=123)
    restored = DeepfakeDetectionConfig.from_json(cfg.to_json())
    assert restored.max_file_size_mb == 123
    assert isinstance(restored.gan.edge_response_sharpness_range, tuple)


# --- Facial & Temporal Analyzers ---

def test_facial_color_mismatch_excludes_face_box():
    facial = FacialAnalyzer(FacialAnalysisParams())
    base = np.zeros((200, 200, 3), dtype=np.uint8)
    for r in range(200):
        for c in range(200):
            base[r, c] = (100, 135, 180) if (r // 10 + c // 10) % 2 == 0 else (180, 215, 250)
    roi = base[40:160, 40:160].copy()
    cm = facial._color_mismatch(roi, base, 40, 40, 120, 120)
    assert cm < 2.0


def test_facial_noise_ratio_no_cutout_border_distortion():
    facial = FacialAnalyzer(FacialAnalysisParams())
    rng = np.random.RandomState(42)
    bright_noisy = np.clip(220 + rng.normal(0, 3, (200, 200, 3)), 0, 255).astype(np.uint8)
    roi = bright_noisy[40:160, 40:160].copy()
    nr = facial._noise_ratio(roi, bright_noisy, 40, 40, 120, 120)
    assert 0.7 <= nr <= 1.3


def test_facial_symmetry_width_1_no_nan():
    facial = FacialAnalyzer(FacialAnalysisParams())
    sym = facial._symmetry_score(np.full((10, 1, 3), 128, dtype=np.uint8))
    assert not math.isnan(sym)
    assert sym == 0.0


def test_facial_blending_non_positive_edge_width():
    for ew in (0, -1):
        facial = FacialAnalyzer(FacialAnalysisParams(blending_edge_width_px=ew))
        score = facial._check_blending(np.full((64, 64, 3), 128, dtype=np.uint8), 10, 10, 30, 30)
        assert 0.0 <= score <= 1.0


def test_temporal_tiny_frames_and_single_frame():
    temporal = TemporalAnalyzer(TemporalAnalysisParams())
    tiny_frames = [np.random.randint(0, 255, (4, 4, 3), dtype=np.uint8) for _ in range(30)]
    score, flags = temporal.analyze(tiny_frames)
    assert not math.isnan(score)

    t_one = TemporalAnalyzer(TemporalAnalysisParams(min_frames_required=1))
    s1, f1 = t_one.analyze([np.full((32, 32, 3), 128, dtype=np.uint8)])
    assert s1 == 0.0
    assert "insufficient_frames" in f1


# --- Metadata & Audio & Detector ---

def test_metadata_tiff_and_exif_toggle_and_aac_and_eof_sig(tmp_path):
    meta = MetadataAnalyzer(MetadataForensicsParams())

    tiff_path = tmp_path / "clean.tiff"
    Image.new("RGB", (64, 64), (100, 150, 200)).save(tiff_path, "TIFF")
    _, flags = meta.analyze(str(tiff_path))
    assert "exif_read_error" not in flags

    meta_no_exif = MetadataAnalyzer(MetadataForensicsParams(check_exif_integrity=False))
    _, flags_no_exif = meta_no_exif.analyze(str(tiff_path))
    assert "exif_data_missing" not in flags_no_exif

    aac_path = tmp_path / "voice.aac"
    aac_path.write_bytes(b"\xff\xf1\x00\x00 rvc ")
    _, aac_flags = meta._scan_signatures(str(aac_path))
    assert any("rvc" in f for f in aac_flags)

    late_sig = tmp_path / "late.mp4"
    late_sig.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * (1200 * 1024) + b"midjourney_v6")
    _, late_flags = meta._scan_signatures(str(late_sig))
    assert any("midjourney_v6" in f for f in late_flags)


def test_metadata_jpeg_exif_thumbnail_not_double_compressed(tmp_path):
    meta = MetadataAnalyzer(MetadataForensicsParams())
    jpg_path = tmp_path / "base.jpg"
    Image.new("RGB", (32, 32), (100, 120, 140)).save(jpg_path, "JPEG")
    raw = jpg_path.read_bytes()
    # Embed a thumbnail SOI/EOI inside a COM segment (0xFFFE)
    with_thumb = raw[:2] + b"\xff\xfe\x00\x06\xff\xd8\xff\xd9" + raw[2:]
    thumb_path = tmp_path / "thumb.jpg"
    thumb_path.write_bytes(with_thumb)
    score, flags = meta._double_compression(str(thumb_path))
    assert "multiple_jpeg_headers" not in flags
    assert score == 0.0


def test_detector_corrupt_video_and_flag_dedup_and_ai_exif(tmp_path):
    det = DeepfakeDetector()

    # Corrupted video returns error verdict instead of raising OSError
    bad_vid = tmp_path / "bad.mp4"
    bad_vid.write_bytes(b"\x00\x00\x00\x18ftypmp42not_a_real_video" * 10)
    res = det.analyze(str(bad_vid))
    assert res.verdict == "error"
    assert "video_load_failed" in res.flags

    # Duplicate flags do not inflate probability
    import time
    dup = det._build_result(
        MediaType.VIDEO,
        {"facial_analysis": 0.0, "temporal_analysis": 0.0, "gan_artifacts": 0.45, "audio_analysis": 0.0, "metadata_forensics": 0.0},
        det.config.scoring.video_weights,
        ["low_color_entropy"] * 5,
        "hash1",
        time.perf_counter(),
    )
    uniq = det._build_result(
        MediaType.VIDEO,
        {"facial_analysis": 0.0, "temporal_analysis": 0.0, "gan_artifacts": 0.45, "audio_analysis": 0.0, "metadata_forensics": 0.0},
        det.config.scoring.video_weights,
        ["low_color_entropy"],
        "hash1",
        time.perf_counter(),
    )
    assert dup.deepfake_probability == uniq.deepfake_probability

    # ai_tool_in_exif with tool suffix maps to full_synthesis
    assert det._infer_manipulation(["ai_tool_in_exif: stable diffusion"]) == "full_synthesis"


def test_extract_frames_rejects_non_positive_fps(tmp_path):
    with pytest.raises(ValueError):
        extract_frames(str(tmp_path / "any.mp4"), fps=0)


def test_audio_pure_silence_not_deepfake(tmp_path):
    wav_path = tmp_path / "silence.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(32000, dtype=np.int16).tobytes())

    det = DeepfakeDetector()
    res = det.analyze(str(wav_path))
    assert res.verdict == "authentic"
    assert res.deepfake_probability == 0.0
    assert "audio_silent" in res.flags


# --- Security ---

def test_file_sanitizer_magic_bytes_and_decompression_bomb(tmp_path):
    fs = FileSanitizer()

    # Arbitrary data starting with \x00\x00\x00 rejected for .mp4
    fake_mp4 = tmp_path / "fake.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00NOT_MP4" * 20)
    ok, _ = fs.validate(str(fake_mp4), "fake.mp4")
    assert not ok

    # WAV renamed to .webp rejected (RIFF subtype check)
    wav_path = tmp_path / "a.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00" * 320)
    ok, _ = fs.validate(str(wav_path), "disguised.webp")
    assert not ok

    # Tiny .webm rejected by zip bomb check
    tiny_webm = tmp_path / "tiny.webm"
    tiny_webm.write_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 10)
    ok, _ = fs.validate(str(tiny_webm), "tiny.webm")
    assert not ok

    # Legitimate domain-like filename photo.com.jpg accepted
    legit = tmp_path / "photo.com.jpg"
    Image.new("RGB", (32, 32), (100, 100, 100)).save(legit, "JPEG")
    ok, msg = fs.validate(str(legit), "photo.com.jpg")
    assert ok, msg

    # Missing file returns (False, ...) instead of FileNotFoundError
    ok, msg = fs.validate(str(tmp_path / "missing.jpg"), "missing.jpg")
    assert not ok

    # Legitimate binary MP4 containing random bytes '<%=' is NOT falsely rejected
    mp4_with_bytes = tmp_path / "video.mp4"
    mp4_with_bytes.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 100 + b"<%=" + b"\x00" * 100)
    ok, msg = fs.validate(str(mp4_with_bytes), "video.mp4")
    assert ok, msg


def test_input_validator_and_feedback_guard_and_hmac_env(monkeypatch):
    ok, _, _ = InputValidator.validate_feedback_payload({
        "file_hash": "",
        "original_verdict": "authentic",
        "corrected_verdict": "deepfake",
        "module_scores": {"facial_analysis": 0.5},
    })
    assert not ok

    ok, _, _ = InputValidator.validate_feedback_payload({
        "file_hash": "abc123",
        "original_verdict": "authentic",
        "corrected_verdict": "deepfake",
        "module_scores": {},
    })
    assert not ok

    ok, _, _ = InputValidator.validate_module_scores({"facial_analysis": True})
    assert not ok

    # FeedbackGuard isolates authentic vs deepfake score histories
    fg = FeedbackGuard()
    for i in range(10):
        ok, _ = fg.check("10.9.0.1", {"facial_analysis": 0.10 + (i % 3) * 0.02}, "authentic")
        assert ok
    ok, msg = fg.check("10.9.0.2", {"facial_analysis": 0.85}, "deepfake")
    assert ok, msg

    # HMAC_SECRET_KEY env var is honored
    monkeypatch.setenv("HMAC_SECRET_KEY", "11" * 32)
    assert sec_mod._get_hmac_key() == bytes.fromhex("11" * 32)


# --- Learning Engine ---

def test_pattern_memory_cross_media_and_empty_query(isolated_db):
    pm = PatternMemory()
    pm.add_pattern({"facial_analysis": 0.9, "gan_artifacts": 0.8, "metadata_forensics": 0.7, "noise_analysis": 0.6},
                   "face_swap", ["blending_boundary_detected"])
    audio_query = {"metadata_forensics": 0.9, "prosody_analysis": 0.8, "spectral_analysis": 0.7, "voice_clone_detect": 0.6}
    assert pm.find_similar(audio_query) is None
    assert pm.find_similar({}) is None


def test_classifier_imbalanced_20_samples_no_nan_and_hmac_integrity(isolated_db):
    _, tmp_path = isolated_db
    le = LearningEngine()
    for i in range(19):
        le.submit_feedback(f"a{i}", f"h{i}", "image", "suspicious", "authentic",
                           {"facial_analysis": 0.1, "gan_artifacts": 0.2}, [])
    le.submit_feedback("f0", "hf0", "image", "authentic", "deepfake",
                       {"facial_analysis": 0.9, "gan_artifacts": 0.8}, [])

    res = le.force_retrain()
    assert res["is_ready"] is True
    assert not math.isnan(res["accuracy"])
    assert res["accuracy"] > 0.0

    # Strict JSON compliance (no NaN)
    status = le.get_learning_status()
    json.dumps(status, allow_nan=False)

    # Tampered model pickle is rejected on reload
    model_path = le.classifier.model_path
    with open(model_path, "ab") as f:
        f.write(b"tampered")
    reloaded = AdaptiveClassifier(model_path=model_path)
    assert reloaded.is_ready is False


def test_thresholds_inverted_feedback_does_not_push_wrong_way(isolated_db):
    at = AdaptiveThresholds()
    for i in range(3):
        at.update_from_feedback(FeedbackRecord(f"ia{i}", "h", "image", "deepfake", "authentic", {"m": 0.8}, []))
        at.update_from_feedback(FeedbackRecord(f"if{i}", "h", "image", "authentic", "deepfake", {"m": 0.2}, []))
    assert at.apply({"m": 0.8})["m"] == 0.8


# --- API Endpoints ---

def test_api_config_validation_and_global_update(client):
    assert client.post("/api/config", json={"scoring": {"authentic_max_score": "NaN"}},
                       environ_base={"REMOTE_ADDR": "10.8.0.1"}).status_code == 400
    assert client.post("/api/config", json={"gan": {"edge_response_sharpness_range": "broken"}},
                       environ_base={"REMOTE_ADDR": "10.8.0.2"}).status_code == 400
    assert client.post("/api/config", json={"temporal": {"analysis_fps": 0}},
                       environ_base={"REMOTE_ADDR": "10.8.0.3"}).status_code == 400
    assert client.post("/api/config", json={"scoring": {"image_weights": {"facial_analysis": -1.0}}},
                       environ_base={"REMOTE_ADDR": "10.8.0.4"}).status_code == 400

    # Non-JSON returns JSON 400 instead of HTML 415
    r_text = client.post("/api/config", data="not json", content_type="text/plain",
                         environ_base={"REMOTE_ADDR": "10.8.0.5"})
    assert r_text.status_code == 400
    assert r_text.is_json

    # Dunder attributes cannot be overwritten
    orig_doc = api_mod.detector.config.scoring.__doc__
    client.post("/api/config", json={"scoring": {"__doc__": "pwned"}},
                environ_base={"REMOTE_ADDR": "10.8.0.6"})
    assert api_mod.detector.config.scoring.__doc__ == orig_doc

    # Global setting max_file_size_mb can be updated and syncs sanitizer + Flask limit
    r_glob = client.post("/api/config", json={"max_file_size_mb": 250},
                         environ_base={"REMOTE_ADDR": "10.8.0.7"})
    assert r_glob.status_code == 200
    assert r_glob.get_json()["config"]["max_file_size_mb"] == 250
    assert sec_mod.file_sanitizer.max_size_bytes == 250 * 1024 * 1024
    assert api_mod.app.config["MAX_CONTENT_LENGTH"] == 250 * 1024 * 1024

    # Partial mutation rollback: invalid second key leaves earlier valid key untouched
    orig_auth = api_mod.detector.config.scoring.authentic_max_score
    r_bad = client.post(
        "/api/config",
        json={"scoring": {"authentic_max_score": 0.11}, "temporal": {"analysis_fps": 0}},
        environ_base={"REMOTE_ADDR": "10.8.2.1"},
    )
    assert r_bad.status_code == 400
    assert api_mod.detector.config.scoring.authentic_max_score == orig_auth


def test_api_config_requires_admin_key_when_set(client, monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "super-secret-key")
    r_no_key = client.post(
        "/api/config",
        json={"max_file_size_mb": 100},
        environ_base={"REMOTE_ADDR": "10.8.2.2"},
    )
    assert r_no_key.status_code == 403

    r_wrong = client.post(
        "/api/config",
        json={"max_file_size_mb": 100},
        headers={"X-Admin-Key": "wrong"},
        environ_base={"REMOTE_ADDR": "10.8.2.3"},
    )
    assert r_wrong.status_code == 403

    r_ok = client.post(
        "/api/config",
        json={"max_file_size_mb": 100},
        headers={"X-Admin-Key": "super-secret-key"},
        environ_base={"REMOTE_ADDR": "10.8.2.4"},
    )
    assert r_ok.status_code == 200
    assert r_ok.get_json()["config"]["max_file_size_mb"] == 100


def test_extract_frames_downscales_large_frames(tmp_path):
    vid_path = str(tmp_path / "big.avi")
    writer = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    assert writer.isOpened()
    for _ in range(5):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    frames = extract_frames(vid_path, fps=10, max_dim=64)
    assert len(frames) > 0
    assert max(frames[0].shape[:2]) == 64


def test_classifier_concurrent_train_and_predict(isolated_db):
    import threading
    _, tmp_path = isolated_db
    store = FeedbackStore()
    clf = AdaptiveClassifier(model_path=str(tmp_path / "race.pkl"))
    clf.MIN_SAMPLES_TO_TRAIN = 4

    for i in range(4):
        store.add(FeedbackRecord(f"a{i}", "h", "image", "s", "authentic", {"m1": 0.1, "m2": 0.2}, []))
        store.add(FeedbackRecord(f"f{i}", "h", "image", "s", "deepfake", {"m1": 0.9, "m2": 0.8}, []))
    clf.train(store)

    errors = []

    def trainer():
        try:
            for k in range(3):
                store.add(FeedbackRecord(f"x{k}", "h", "audio", "s", "deepfake", {"m1": 0.8, "m3": 0.9}, []))
                clf.train(store)
        except Exception as e:
            errors.append(e)

    def predictor():
        try:
            for _ in range(25):
                clf.predict({"m1": 0.7, "m2": 0.6})
        except Exception as e:
            errors.append(e)

    t1 = threading.Thread(target=trainer)
    t2 = threading.Thread(target=predictor)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert not errors


def test_rate_limiter_debit_enforces_batch_cost():
    rl = sec_mod.RateLimiter()
    ok, _ = rl.check("10.9.9.1", "analyze")
    assert ok
    rl.debit("10.9.9.1", "analyze", 15)
    ok_after, _ = rl.check("10.9.9.1", "analyze")
    assert not ok_after


def test_submit_feedback_atomic_rollback(isolated_db, monkeypatch):
    le = LearningEngine()

    def boom(*args, **kwargs):
        raise RuntimeError("pattern write failed")

    monkeypatch.setattr(le.pattern_memory, "add_pattern", boom)
    with pytest.raises(RuntimeError):
        le.submit_feedback("rec_fail", "h1", "image", "authentic", "deepfake", {"m1": 0.9}, [])

    assert le.feedback_store.count == 0
    assert le.pattern_memory.count == 0
    assert le.thresholds.summary == {}


def test_api_batch_returns_total_time_and_enforces_limit(client):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (100, 120, 140)).save(buf, format="JPEG")
    buf.seek(0)
    r = client.post(
        "/api/analyze/batch",
        data={"files": [(buf, "ok.jpg"), (io.BytesIO(b"hi"), "bad.txt")]},
        content_type="multipart/form-data",
        environ_base={"REMOTE_ADDR": "10.8.1.1"},
    )
    assert r.status_code == 200
    data = r.get_json()
    assert "total_time_ms" in data
    assert data["total"] == 2

    # Exceeding MAX_BATCH_FILES returns 400
    too_many = [(io.BytesIO(b"\xff\xd8\xff"), f"f{i}.jpg") for i in range(api_mod.MAX_BATCH_FILES + 1)]
    r_many = client.post(
        "/api/analyze/batch",
        data={"files": too_many},
        content_type="multipart/form-data",
        environ_base={"REMOTE_ADDR": "10.8.1.2"},
    )
    assert r_many.status_code == 400


def test_learning_engine_concurrent_feedback_preserves_all(tmp_path, monkeypatch):
    import threading
    from sqlalchemy import event

    db_path = tmp_path / "concurrent.db"
    eng = create_engine(f"sqlite:///{db_path}")

    @event.listens_for(eng, "connect")
    def _pragmas(conn, _):
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.close()

    le_db.Base.metadata.create_all(bind=eng)
    TestSession = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    monkeypatch.setattr(le_db, "SessionLocal", TestSession)
    monkeypatch.setattr(le_clf, "DATA_DIR", str(tmp_path))

    le = LearningEngine()
    errors = []

    def worker(i):
        try:
            res = le.submit_feedback(
                record_id=f"rec_{i}",
                file_hash=f"hash_{i}",
                media_type="image",
                original_verdict="suspicious",
                corrected_verdict="deepfake",
                module_scores={"facial_analysis": 0.5 + i * 0.01},
                flags=[],
            )
            assert res["status"] == "feedback_recorded"
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert le.feedback_store.count == 12
    assert le.thresholds.summary["facial_analysis"]["deepfake_samples"] == 12


def test_api_feedback_duplicate_returns_409_and_retrain_auth(client, isolated_db, monkeypatch):
    monkeypatch.setattr(api_mod.detector, "learner", LearningEngine())
    payload = {
        "file_hash": "dup_hash_123",
        "media_type": "image",
        "original_verdict": "suspicious",
        "corrected_verdict": "deepfake",
        "module_scores": {"facial_analysis": 0.8},
        "flags": [],
        "manipulation_type": "unknown",
    }
    r1 = client.post("/api/feedback", json=payload, environ_base={"REMOTE_ADDR": "10.8.2.1"})
    assert r1.status_code == 200
    assert r1.get_json()["status"] == "feedback_recorded"

    r2 = client.post("/api/feedback", json=payload, environ_base={"REMOTE_ADDR": "10.8.2.2"})
    assert r2.status_code == 409
    assert r2.get_json()["status"] == "duplicate_feedback"
    assert api_mod.detector.learner.feedback_store.count == 1

    monkeypatch.setenv("ADMIN_API_KEY", "secret-key")
    r_unauth = client.post("/api/learning/retrain", environ_base={"REMOTE_ADDR": "10.8.2.3"})
    assert r_unauth.status_code == 403
    r_auth = client.post(
        "/api/learning/retrain",
        headers={"X-Admin-Key": "secret-key"},
        environ_base={"REMOTE_ADDR": "10.8.2.4"},
    )
    assert r_auth.status_code == 200


def test_detector_downscales_large_image(tmp_path, monkeypatch):
    img_path = tmp_path / "big.jpg"
    arr = np.full((2400, 3200, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(img_path), arr)

    det = DeepfakeDetector()
    seen_shapes = []

    def fake_facial(bgr):
        seen_shapes.append(bgr.shape[:2])
        return 0.0, ["no_face_detected"]

    monkeypatch.setattr(det.facial, "analyze_image", fake_facial)
    res = det.analyze(str(img_path))
    assert res.media_type == "image"
    assert seen_shapes and max(seen_shapes[0]) == 1600


def test_metadata_oversized_jpeg_tail_check(tmp_path):
    jpg_path = tmp_path / "padded.jpg"
    # Valid JPEG header + 8.5 MB padding + EOI + trailing SOI marker
    blob = b"\xff\xd8\xff\xda\x00\x02sc" + (b"\x00" * (8 * 1024 * 1024 + 512 * 1024)) + b"\xff\xd9\x00\xff\xd8"
    jpg_path.write_bytes(blob)
    analyzer = MetadataAnalyzer(MetadataForensicsParams())
    score, flags = analyzer._double_compression(str(jpg_path))
    assert score == 0.6
    assert "multiple_jpeg_headers" in flags


def test_facial_analyze_frames_ignores_non_face_frames(monkeypatch):
    fa = FacialAnalyzer(FacialAnalysisParams())
    frames = [np.zeros((10, 10, 3), dtype=np.uint8) for _ in range(4)]
    outputs = iter([
        (0.0, ["no_face_detected"]),
        (0.8, ["blending_boundary_detected"]),
        (0.0, ["no_face_detected"]),
        (0.6, ["blending_boundary_detected", "ela_manipulation_detected"]),
    ])
    monkeypatch.setattr(fa, "analyze_image", lambda _f: next(outputs))
    score, flags = fa.analyze_frames(frames)
    assert math.isclose(score, 0.7, abs_tol=1e-6)
    assert flags == ["blending_boundary_detected", "ela_manipulation_detected"]

    monkeypatch.setattr(fa, "analyze_image", lambda _f: (0.0, ["no_face_detected"]))
    score_none, flags_none = fa.analyze_frames(frames)
    assert score_none == 0.0
    assert flags_none == ["no_face_detected"]


def test_api_config_bounds_and_auth_metadata(client, monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "k123")
    r_get = client.get("/api/config", environ_base={"REMOTE_ADDR": "10.8.3.1"})
    assert r_get.status_code == 200
    body = r_get.get_json()
    assert body["admin_key_required"] is True
    assert body["write_enabled"] is False

    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    r_inv = client.post(
        "/api/config",
        json={"scoring": {"authentic_max_score": 0.9, "suspicious_max_score": 0.2}},
        environ_base={"REMOTE_ADDR": "10.8.3.2"},
    )
    assert r_inv.status_code == 400

    r_big = client.post(
        "/api/config",
        json={"max_file_size_mb": 999999},
        environ_base={"REMOTE_ADDR": "10.8.3.3"},
    )
    assert r_big.status_code == 400

    r_fps = client.post(
        "/api/config",
        json={"temporal": {"analysis_fps": 120}},
        environ_base={"REMOTE_ADDR": "10.8.3.4"},
    )
    assert r_fps.status_code == 400


def test_pattern_memory_cache_invalidates_on_add(isolated_db):
    pm = PatternMemory()
    assert pm.patterns == []
    pm.add_pattern({"facial_analysis": 0.9, "gan_artifacts": 0.8}, "face_swap", ["f1"])
    cached = pm.patterns
    assert len(cached) == 1
    assert cached[0]["manipulation_type"] == "face_swap"
    # Mutating returned list must not corrupt internal cache
    cached.clear()
    assert len(pm.patterns) == 1
