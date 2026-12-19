"""
Deepfake Detection — GAN / AI Artifact Detection Module
Detects GAN-generated artifacts via FFT grid analysis, high-frequency
energy ratios, color entropy, checkerboard patterns, noise uniformity,
and edge sharpness.
"""
import logging
from typing import Tuple, List

import numpy as np
import cv2

from models import GANArtifactParams
import gan_math

logger = logging.getLogger("deepfake_engine")


def _gray_bytes(gray: np.ndarray) -> Tuple[bytes, int, int]:
    u8 = np.ascontiguousarray(gray, dtype=np.uint8)
    h, w = u8.shape
    return u8.tobytes(), h, w


class GANArtifactAnalyzer:
    def __init__(self, params: GANArtifactParams):
        self.p = params

    def analyze_image(self, bgr: np.ndarray) -> Tuple[float, List[str]]:
        combined, _, flags = self.analyze_image_detailed(bgr)
        return combined, flags

    def analyze_image_detailed(self, bgr: np.ndarray) -> Tuple[float, float, List[str]]:
        flags = []
        scores = []
        nu_score = 0.0

        gray_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray_bytes = gray_u8.tobytes()
        h, w = gray_u8.shape
        gray = gray_u8.astype(np.float64)

        # FFT grid artifact & high-frequency energy ratio (shared 2D FFT)
        fft_score, hf_score, fh_flags = gan_math.fft_and_high_freq(
            gray_bytes, h, w,
            self.p.fft_grid_artifact_check,
            self.p.high_freq_energy_ratio_max,
        )
        if self.p.fft_grid_artifact_check:
            scores.append(fft_score)
        scores.append(hf_score)
        flags.extend(fh_flags)

        # Color histogram entropy
        ent_score, ent_flags = self._color_entropy(bgr)
        scores.append(ent_score)
        flags.extend(ent_flags)

        # Checkerboard artifact
        if self.p.checkerboard_artifact_check:
            cb_score, cb_flags = gan_math.checkerboard_score(gray_bytes, h, w)
            scores.append(cb_score)
            flags.extend(cb_flags)

        # Noise uniformity
        if self.p.noise_pattern_consistency_check:
            nu_score, nu_flags = gan_math.noise_uniformity_score(
                gray_bytes, h, w, self.p.noise_variance_uniformity_max
            )
            scores.append(nu_score)
            flags.extend(nu_flags)

        # Edge sharpness
        es_score, es_flags = self._edge_sharpness(gray)
        scores.append(es_score)
        flags.extend(es_flags)

        # DCT block analysis
        if getattr(self.p, 'dct_block_analysis', True):
            dct_score, dct_flags = gan_math.dct_block_score(gray_bytes, h, w)
            scores.append(dct_score)
            flags.extend(dct_flags)

        if not scores:
            return 0.0, nu_score, flags
        # Use a blend of max signal and mean to avoid diluting a single strong
        # deepfake indicator across many clean sub-checks.
        top_scores = sorted(scores, reverse=True)
        max_score = top_scores[0]
        mean_score = float(np.mean(scores))
        if max_score > 0.4:
            combined = 0.5 * max_score + 0.5 * mean_score
        else:
            combined = 0.7 * mean_score + 0.3 * max_score
        return float(combined), float(nu_score), flags

    def _fft_check(self, gray, fft_mag=None):
        gb, h, w = _gray_bytes(gray)
        fft_score, _, flags = gan_math.fft_and_high_freq(
            gb, h, w, True, self.p.high_freq_energy_ratio_max
        )
        return fft_score, [f for f in flags if f == "fft_grid_artifact"]

    def _high_freq_check(self, gray, fft_mag=None):
        gb, h, w = _gray_bytes(gray)
        _, hf_score, flags = gan_math.fft_and_high_freq(
            gb, h, w, False, self.p.high_freq_energy_ratio_max
        )
        return hf_score, flags

    def _color_entropy(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        # Mask out uniform monochrome backdrops (pure white/black studio walls)
        active_mask = ~(((s < 20) & (v > 220)) | (v < 20))
        if np.count_nonzero(active_mask) > (bgr.shape[0] * bgr.shape[1] * 0.1):
            h_vals = hsv[:, :, 0][active_mask]
            h_hist, _ = np.histogram(h_vals, bins=180, range=(0, 180))
        else:
            h_hist = cv2.calcHist([hsv], [0], None, [180], [0, 180]).flatten()

        h_hist = h_hist.astype(float)
        if h_hist.sum() == 0:
            return 0.0, []
        h_hist = h_hist / h_hist.sum()
        h_hist = h_hist[h_hist > 0]
        entropy = float(-np.sum(h_hist * np.log2(h_hist)))
        flags = []
        if entropy < self.p.color_histogram_entropy_min:
            flags.append("low_color_entropy")
        score = 1.0 - min(entropy / 7.0, 1.0)
        return float(score), flags

    def _checkerboard_check(self, gray):
        gb, h, w = _gray_bytes(gray)
        return gan_math.checkerboard_score(gb, h, w)

    def _noise_uniformity(self, gray):
        gb, h, w = _gray_bytes(gray)
        return gan_math.noise_uniformity_score(gb, h, w, self.p.noise_variance_uniformity_max)

    def _edge_sharpness(self, gray):
        edges = cv2.Canny(gray.astype(np.uint8), 50, 150)
        h, w = gray.shape
        non_bg_mask = (gray > 15) & (gray < 240)
        active_pixels = np.count_nonzero(non_bg_mask)
        if active_pixels > (h * w * 0.15):
            edge_ratio = np.count_nonzero(edges[non_bg_mask]) / float(active_pixels)
        else:
            edge_ratio = edges.mean() / 255.0

        lo, hi = self.p.edge_response_sharpness_range
        flags = []
        if edge_ratio < lo:
            flags.append("edges_too_soft")
            score = (lo - edge_ratio) / max(lo, 1e-6)
        elif edge_ratio > hi:
            flags.append("edges_too_sharp")
            score = (edge_ratio - hi) / (1.0 - hi)
        else:
            score = 0.0
        return min(float(score), 1.0), flags

    def _dct_check(self, gray: np.ndarray) -> Tuple[float, List[str]]:
        gb, h, w = _gray_bytes(gray)
        return gan_math.dct_block_score(gb, h, w)
