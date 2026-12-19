import pytest
import numpy as np
import cv2
import os

from detector import DeepfakeDetector
from media_utils import detect_media_type
from models import MediaType, Verdict

@pytest.fixture
def detector():
    return DeepfakeDetector()

def test_detect_media_type():
    assert detect_media_type("photo.jpg") == MediaType.IMAGE
    assert detect_media_type("clip.mp4") == MediaType.VIDEO
    assert detect_media_type("voice.wav") == MediaType.AUDIO
    with pytest.raises(ValueError):
        detect_media_type("notes.txt")

def test_detector_analyze_image(detector, tmp_path, monkeypatch):
    # Create a real small image
    img_path = str(tmp_path / "test.jpg")
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    cv2.imwrite(img_path, img)

    # Mock the analyzers to return deterministic values
    def mock_analyze_image(img_arg):
        return 0.9, ["mock_flag"]

    def mock_analyze_image_detailed(img_arg):
        return 0.9, 0.9, ["mock_flag"]

    monkeypatch.setattr(detector.facial, "analyze_image", mock_analyze_image)
    monkeypatch.setattr(detector.gan, "analyze_image_detailed", mock_analyze_image_detailed)
    
    def mock_metadata_analyze(path_arg):
        return 0.9, ["meta_flag"]
    monkeypatch.setattr(detector.metadata, "analyze", mock_metadata_analyze)

    result = detector.analyze(img_path)
    assert result.media_type == MediaType.IMAGE.value
    # With high scores, verdict should be deepfake
    assert result.verdict == Verdict.DEEPFAKE.value
    assert "mock_flag" in result.flags
    assert "meta_flag" in result.flags

def test_detector_size_limit(detector, tmp_path):
    p = tmp_path / "large.jpg"
    with open(p, "wb") as f:
        # Just seek to make a sparse file
        f.seek((600 * 1024 * 1024) - 1)
        f.write(b"\0")
    
    result = detector.analyze(str(p))
    assert result.verdict == "error"
    assert "file_exceeds_max_size" in result.flags

def test_detector_authentic_studio_portrait(detector, tmp_path):
    """Ensure authentic portraits on plain/studio backdrops are classified as authentic."""
    p = tmp_path / "portrait.jpg"
    # Create an image with a white studio backdrop (240-250) and a natural subject
    img = np.ones((256, 256, 3), dtype=np.uint8) * 245
    # Add a person silhouette/skin region
    cv2.circle(img, (128, 110), 50, (140, 175, 220), -1)  # Face skin tone in BGR
    cv2.rectangle(img, (78, 150), (178, 256), (30, 30, 30), -1)  # Dark clothing
    # Add soft eye/mouth features
    cv2.circle(img, (110, 100), 5, (50, 40, 30), -1)
    cv2.circle(img, (146, 100), 5, (50, 40, 30), -1)
    cv2.ellipse(img, (128, 130), (15, 6), 0, 0, 180, (60, 50, 180), -1)
    # Natural camera sensor noise
    noise = np.random.normal(0, 2, img.shape).astype(np.int16)
    noisy_img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(str(p), noisy_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    result = detector.analyze(str(p))
    assert result.verdict == Verdict.AUTHENTIC.value
    assert result.deepfake_probability <= 0.30
    assert "face_bg_color_mismatch" not in result.flags
    assert "checkerboard_pattern" not in result.flags
    assert "fft_grid_artifact" not in result.flags


def test_detector_no_face_skips_gan_flags(detector, tmp_path):
    """Non-face images skip GAN analysis and do not leak GAN warning flags."""
    p = tmp_path / "plain.png"
    img = np.full((128, 128, 3), 140, dtype=np.uint8)
    cv2.imwrite(str(p), img)

    result = detector.analyze(str(p))
    assert result.module_scores["gan_artifacts"] == 0.0
    assert "no_face_detected" in result.flags
    assert "non_photographic_or_no_face" in result.flags
    for leaked in ("low_color_entropy", "edges_too_soft", "suppressed_high_frequency"):
        assert leaked not in result.flags


def test_detector_analyze_video_end_to_end(detector, tmp_path):
    """End-to-end video analysis on a small synthetic OpenCV video."""
    vid_path = str(tmp_path / "sample.avi")
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(vid_path, fourcc, 10.0, (96, 96))
    assert writer.isOpened()
    rng = np.random.RandomState(7)
    for i in range(35):
        frame = rng.randint(40, 200, (96, 96, 3), dtype=np.uint8)
        cv2.circle(frame, (20 + i, 48), 10, (220, 180, 120), -1)
        writer.write(frame)
    writer.release()

    result = detector.analyze(vid_path)
    assert result.media_type == MediaType.VIDEO.value
    assert result.verdict != "error"
    assert "temporal_analysis" in result.module_scores
    assert "gan_artifacts" in result.module_scores
