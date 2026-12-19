"""
==============================================================================
  DEEPFAKE DETECTION ENGINE — Backend Parameters & Analysis Pipeline
==============================================================================
  Defines all detection parameters, thresholds, feature extractors, and
  scoring logic for identifying AI-generated / manipulated media content.
==============================================================================
"""

import json
from dataclasses import dataclass, field, asdict
from enum import Enum


# ─────────────────────────────────────────────────────────────────────────────
# 1. ENUMS — Media Types & Verdict Labels
# ─────────────────────────────────────────────────────────────────────────────

class MediaType(Enum):
    """Supported media types for deepfake analysis."""
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"


class Verdict(Enum):
    """Final classification labels."""
    AUTHENTIC = "authentic"
    SUSPICIOUS = "suspicious"
    DEEPFAKE = "deepfake"


class ManipulationType(Enum):
    """Known deepfake manipulation categories."""
    FACE_SWAP = "face_swap"
    FACE_REENACTMENT = "face_reenactment"
    LIP_SYNC = "lip_sync"
    FULL_SYNTHESIS = "full_synthesis"
    VOICE_CLONE = "voice_clone"
    TEXT_TO_SPEECH = "text_to_speech"
    BACKGROUND_MANIPULATION = "background_manipulation"
    ATTRIBUTE_EDITING = "attribute_editing"
    UNKNOWN = "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# 2. FACIAL ANALYSIS PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FacialAnalysisParams:
    """
    Parameters for face-level deepfake detection.
    These examine geometric, textural, and biological consistency of faces.
    """

    # — Landmark Consistency —
    landmark_symmetry_tolerance: float = 0.24     # acceptable asymmetry ratio (0 = perfect)

    # — Blending Boundary Detection —
    blending_edge_width_px: int = 12              # search width around face boundary
    blending_gradient_threshold: float = 0.35     # sharp gradient = likely paste boundary
    color_mismatch_tolerance: float = 26.0        # max ΔE (CIE-Lab) between face & background skin

    # — Skin & Texture —
    pore_visibility_min_score: float = 0.40       # natural skin pore pattern detection
    skin_smoothness_anomaly_threshold: float = 0.70   # over-smoothed = GAN artifact
    teeth_detail_score_min: float = 0.50          # deepfakes often blur/merge teeth

    # — Facial Region Coherence —
    face_bg_noise_ratio_threshold: float = 1.8    # noise level ratio (face vs. background)


# ─────────────────────────────────────────────────────────────────────────────
# 3. TEMPORAL / VIDEO ANALYSIS PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TemporalAnalysisParams:
    """
    Parameters for frame-to-frame temporal consistency checks (video only).
    """

    # — Frame Sampling —
    analysis_fps: int = 10                        # frames per second to sample for analysis
    min_frames_required: int = 30                 # minimum frames needed for temporal analysis

    # — Flicker & Stability —
    flicker_detection_threshold: float = 0.12     # luminance variance between consecutive frames

    # — Motion & Flow —
    optical_flow_consistency_min: float = 0.75    # natural motion coherence score

    # — Temporal Artifacts —
    frame_duplication_check: bool = True           # detect repeated / held frames
    compression_artifact_sensitivity: float = 0.60 # detect double-compression artifacts


# ─────────────────────────────────────────────────────────────────────────────
# 4. AUDIO ANALYSIS PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AudioAnalysisParams:
    """
    Parameters for detecting AI-generated or cloned voice audio.
    """

    # — Spectral Analysis —
    sample_rate_hz: int = 16000                   # target sample rate for analysis
    n_mfcc: int = 40                              # Mel-frequency cepstral coefficients
    spectral_rolloff_threshold: float = 0.85      # frequency below which 85% energy sits
    spectral_flatness_max: float = 0.60           # overly flat spectrum = synthetic

    # — Prosody & Naturalness —
    pitch_variance_min: float = 10.0              # monotone = suspicious (Hz std dev)

    # — Voice Cloning Artifacts —
    harmonic_to_noise_ratio_min: float = 15.0     # dB — lower = noisy / synthetic edge


# ─────────────────────────────────────────────────────────────────────────────
# 5. GAN / AI ARTIFACT DETECTION PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GANArtifactParams:
    """
    Parameters for detecting GAN-specific and diffusion-model artifacts
    at the pixel / frequency level.
    """

    # — Frequency Domain —
    fft_grid_artifact_check: bool = True          # periodic spectral peaks from upsampling
    dct_block_analysis: bool = True               # DCT coefficient distribution anomalies
    high_freq_energy_ratio_max: float = 0.25      # GANs often suppress high-frequency detail

    # — Noise Fingerprinting —
    noise_pattern_consistency_check: bool = True   # sensor noise should be spatially consistent
    noise_variance_uniformity_max: float = 0.30    # variance of local noise estimates

    # — Color & Tone —
    color_histogram_entropy_min: float = 4.0       # low entropy = flat / synthetic palette

    # — Edge & Detail —
    edge_response_sharpness_range: tuple = (0.012, 0.90)  # too sharp or too soft = artifact
    checkerboard_artifact_check: bool = True        # common in transposed convolutions


# ─────────────────────────────────────────────────────────────────────────────
# 6. METADATA & PROVENANCE PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MetadataForensicsParams:
    """
    Parameters for file-level metadata and provenance inspection.
    """

    # — EXIF / Metadata —
    check_exif_integrity: bool = True              # missing/stripped EXIF = suspicious
    check_software_tag: bool = True                # known AI tools in Software field

    # — File Structure —
    check_double_compression: bool = True          # JPEG re-saved detection
    quantization_table_analysis: bool = True       # mismatched quant tables = editing

    # — Known Source Matching —
    ai_generator_signature_db_enabled: bool = True  # match against known AI model fingerprints
    known_signatures: list = field(default_factory=lambda: [
        "stable_diffusion_v1",
        "stable_diffusion_xl",
        "midjourney_v5",
        "midjourney_v6",
        "dall_e_3",
        "runway_gen2",
        "synthesia",
        "heygen",
        "eleven_labs",
        "bark_tts",
        "tortoise_tts",
        "so_vits_svc",
        "rvc",
    ])


# ─────────────────────────────────────────────────────────────────────────────
# 7. SCORING & THRESHOLD CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ScoringConfig:
    """
    Weights and thresholds for combining individual detector scores
    into a final deepfake probability and verdict.
    """

    # — Per-Module Weights (must sum to 1.0 for each media type) —
    image_weights: dict = field(default_factory=lambda: {
        "facial_analysis":    0.30,
        "gan_artifacts":      0.30,
        "metadata_forensics": 0.15,
        "noise_analysis":     0.25,
    })

    video_weights: dict = field(default_factory=lambda: {
        "facial_analysis":    0.25,
        "temporal_analysis":  0.25,
        "gan_artifacts":      0.20,
        "audio_analysis":     0.15,
        "metadata_forensics": 0.15,
    })

    audio_weights: dict = field(default_factory=lambda: {
        "spectral_analysis":  0.30,
        "prosody_analysis":   0.25,
        "voice_clone_detect": 0.30,
        "metadata_forensics": 0.15,
    })

    # — Verdict Thresholds (0.0 – 1.0 deepfake probability) —
    authentic_max_score: float = 0.30              # ≤ 0.30 → AUTHENTIC
    suspicious_max_score: float = 0.70             # 0.31 – 0.70 → SUSPICIOUS
    # > 0.70 → DEEPFAKE

    # — Confidence —
    min_confidence_for_verdict: float = 0.60       # below this → "inconclusive"


# ─────────────────────────────────────────────────────────────────────────────
# 8. MASTER CONFIGURATION — Aggregates All Parameter Groups
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DeepfakeDetectionConfig:
    """
    Master configuration object that bundles every parameter group
    required for the deepfake detection pipeline.
    """
    facial:    FacialAnalysisParams   = field(default_factory=FacialAnalysisParams)
    temporal:  TemporalAnalysisParams = field(default_factory=TemporalAnalysisParams)
    audio:     AudioAnalysisParams    = field(default_factory=AudioAnalysisParams)
    gan:       GANArtifactParams      = field(default_factory=GANArtifactParams)
    metadata:  MetadataForensicsParams = field(default_factory=MetadataForensicsParams)
    scoring:   ScoringConfig          = field(default_factory=ScoringConfig)

    # — Global Settings —
    max_file_size_mb: int = 500                    # reject files larger than this

    def to_json(self, indent: int = 2) -> str:
        """Serialize the entire config to a JSON string."""
        return json.dumps(asdict(self), indent=indent, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> "DeepfakeDetectionConfig":
        """Deserialize a JSON string back into a config object."""
        data = json.loads(json_str)
        gan_data = dict(data.get("gan", {}))
        if "edge_response_sharpness_range" in gan_data and isinstance(gan_data["edge_response_sharpness_range"], list):
            gan_data["edge_response_sharpness_range"] = tuple(gan_data["edge_response_sharpness_range"])

        kwargs = {
            "facial": FacialAnalysisParams(**data.get("facial", {})),
            "temporal": TemporalAnalysisParams(**data.get("temporal", {})),
            "audio": AudioAnalysisParams(**data.get("audio", {})),
            "gan": GANArtifactParams(**gan_data),
            "metadata": MetadataForensicsParams(**data.get("metadata", {})),
            "scoring": ScoringConfig(**data.get("scoring", {})),
        }
        if "max_file_size_mb" in data:
            kwargs["max_file_size_mb"] = data["max_file_size_mb"]
        return cls(**kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# 9. ANALYSIS RESULT STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DetectionResult:
    """
    Structured output from a deepfake analysis run.
    """
    media_type: str                                # image | video | audio
    verdict: str                                   # authentic | suspicious | deepfake
    deepfake_probability: float                    # 0.0 – 1.0
    confidence: float                              # 0.0 – 1.0
    manipulation_type: str = "unknown"             # detected manipulation category
    module_scores: dict = field(default_factory=dict)  # per-module breakdown
    flags: list = field(default_factory=list)       # human-readable warning flags
    processing_time_ms: float = 0.0
    file_hash: str = ""                            # SHA-256 of input file

    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# 10. QUICK DEMO — Print Default Configuration
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = DeepfakeDetectionConfig()

    print("=" * 72)
    print("  DEEPFAKE DETECTION ENGINE - Default Parameters")
    print("=" * 72)

    sections = {
        "Facial Analysis":    config.facial,
        "Temporal Analysis":  config.temporal,
        "Audio Analysis":     config.audio,
        "GAN Artifact Detection": config.gan,
        "Metadata Forensics": config.metadata,
        "Scoring Config":     config.scoring,
    }

    for title, section in sections.items():
        print(f"\n{'-' * 72}")
        print(f"  {title}")
        print(f"{'-' * 72}")
        for key, value in asdict(section).items():
            print(f"    {key:45s} = {value}")

    print(f"\n{'-' * 72}")
    print(f"  Global Settings")
    print(f"{'-' * 72}")
    print(f"    {'max_file_size_mb':45s} = {config.max_file_size_mb}")
    print(f"\n{'=' * 72}")
    print("  Configuration exported successfully.")
    print(f"{'=' * 72}")

    # Export to JSON for downstream use
    config_json = config.to_json()
    print(f"\n  JSON size: {len(config_json):,} characters")
