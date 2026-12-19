"""
Deepfake Detection — Facial Analysis Module
Analyzes face regions for deepfake artifacts (skin smoothness, blending,
color mismatch, noise ratio, symmetry).
"""
import logging
from typing import Tuple, List

import numpy as np
import cv2

from models import FacialAnalysisParams
from analyzers.helpers import _safe_div

logger = logging.getLogger("deepfake_engine")


class FacialAnalyzer:
    """Analyzes face regions for deepfake artifacts."""

    def __init__(self, params: FacialAnalysisParams):
        self.p = params
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    # ---- public ----
    def analyze_image(self, bgr: np.ndarray) -> Tuple[float, List[str]]:
        flags = []
        scores = []
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))

        if len(faces) == 0:
            return 0.0, ["no_face_detected"]

        ctx = {"gray": gray}
        for (x, y, w, h) in faces:
            roi = bgr[y:y+h, x:x+w]
            
            # Skin color heuristic to filter out false positive faces (like game textures)
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            # Standard skin color range in HSV
            lower_skin = np.array([0, 20, 70], dtype=np.uint8)
            upper_skin = np.array([20, 255, 255], dtype=np.uint8)
            mask1 = cv2.inRange(hsv, lower_skin, upper_skin)
            lower_skin2 = np.array([170, 20, 70], dtype=np.uint8)
            upper_skin2 = np.array([180, 255, 255], dtype=np.uint8)
            mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
            skin_mask = cv2.bitwise_or(mask1, mask2)
            skin_ratio = cv2.countNonZero(skin_mask) / (w * h)

            # Fallback for monochrome / black & white portraits:
            # Faces in B&W or heavily desaturated images will have low saturation (S < 30).
            # Verify luminance is in typical facial range (V between 40 and 230).
            if skin_ratio < 0.05 and np.mean(hsv[:, :, 1]) < 30:
                desat_mask = (hsv[:, :, 1] < 30) & (hsv[:, :, 2] > 40) & (hsv[:, :, 2] < 230)
                desat_ratio = np.count_nonzero(desat_mask) / float(w * h)
                if desat_ratio > 0.30:
                    skin_ratio = desat_ratio

            # If less than 5% of the bounding box is skin colored, it's probably a hallucinated face
            if skin_ratio < 0.05:
                continue

            s, f = self._analyze_face_roi(roi, bgr, x, y, w, h, ctx=ctx)
            scores.append(s)
            flags.extend(f)

        if not scores:
            return 0.0, ["no_face_detected"]

        return float(np.mean(scores)), flags

    def analyze_frames(self, frames: List[np.ndarray]) -> Tuple[float, List[str]]:
        if not frames:
            return 0.0, ["no_frames"]
        per_frame = [self.analyze_image(f) for f in frames]
        face_results = [(s, f) for s, f in per_frame if "no_face_detected" not in f]
        if not face_results:
            return 0.0, ["no_face_detected"]
        avg = float(np.mean([s for s, _ in face_results]))
        all_flags = []
        for _, f in face_results:
            all_flags.extend(f)
        return avg, list(dict.fromkeys(all_flags))

    # ---- internals ----
    def _analyze_face_roi(self, roi, full, x, y, w, h, ctx=None):
        flags = []
        scores = []

        # Skin smoothness (over-smoothed = GAN)
        # Real human skin typically has variance >= 22. Heavy synthetic smoothing drops below 18.
        lap = cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_64F)
        variance = lap.var()
        if variance < 22.0:
            smooth_score = float(np.clip((22.0 - variance) / 12.0, 0.0, 1.0))
            if smooth_score > self.p.skin_smoothness_anomaly_threshold:
                flags.append("skin_over_smoothed")
        else:
            smooth_score = 0.0
        scores.append(smooth_score)

        # Blending boundary check
        blend_score = self._check_blending(full, x, y, w, h, ctx=ctx)
        if blend_score > self.p.blending_gradient_threshold:
            flags.append("blending_boundary_detected")
        scores.append(blend_score)

        # Color mismatch face vs background
        cm = self._color_mismatch(roi, full, x, y, w, h, ctx=ctx)
        effective_cm_tol = self.p.color_mismatch_tolerance
        if cm > effective_cm_tol:
            flags.append("face_bg_color_mismatch")
            cm_norm = min(max(0.0, (cm - effective_cm_tol) / 25.0) + 0.35, 1.0)
        else:
            cm_norm = min(max(0.0, (cm - 15.0) / 45.0), 0.20) if cm > 15.0 else 0.0
        scores.append(cm_norm)

        # Noise ratio face vs background
        nr = self._noise_ratio(roi, full, x, y, w, h, ctx=ctx)
        if nr > self.p.face_bg_noise_ratio_threshold:
            flags.append("face_bg_noise_mismatch")
            nr_norm = min(0.70 + (nr - self.p.face_bg_noise_ratio_threshold) * 1.0, 1.0)
        else:
            nr_norm = min(max(0.0, (nr - 1.5) / 0.3) * 0.15, 0.15) if nr > 1.5 else 0.0
        scores.append(nr_norm)

        # Symmetry check
        sym = self._symmetry_score(roi)
        effective_sym_tol = self.p.landmark_symmetry_tolerance
        if sym > effective_sym_tol:
            flags.append("facial_asymmetry_anomaly")
        scores.append(min(max(0.0, (sym - 0.15) / 0.35), 1.0))

        # Error Level Analysis (ELA) — detects splicing / manipulation
        ela_score = self._ela_analysis(roi)
        if ela_score > 0.55:
            flags.append("ela_manipulation_detected")
            scores.append(float(np.clip((ela_score - 0.50) / 0.30 + 0.50, 0.0, 1.0)))
        else:
            scores.append(min(max(0.0, (ela_score - 0.35) / 0.20) * 0.20, 0.20) if ela_score > 0.35 else 0.0)

        # Pore / texture detail score (multi-scale frequency analysis)
        pore_score = self._pore_visibility(roi)
        if pore_score < self.p.pore_visibility_min_score:
            flags.append("low_skin_texture_detail")
            pore_anomaly = float(np.clip(1.0 - (pore_score / max(self.p.pore_visibility_min_score, 0.01)), 0.0, 1.0))
        else:
            pore_anomaly = 0.0
        scores.append(pore_anomaly)

        # Teeth detail analysis
        teeth_score = self._teeth_detail(roi)
        if teeth_score < self.p.teeth_detail_score_min:
            flags.append("teeth_detail_anomaly")
            teeth_anomaly = float(np.clip(1.0 - (teeth_score / max(self.p.teeth_detail_score_min, 0.01)), 0.0, 1.0))
        else:
            teeth_anomaly = 0.0
        scores.append(teeth_anomaly)

        top_scores = sorted(scores, reverse=True)
        max_score = top_scores[0]
        mean_score = float(np.mean(scores))
        if max_score > 0.4:
            return float(0.75 * max_score + 0.25 * mean_score), flags
        return mean_score, flags

    def _check_blending(self, img, x, y, w, h, ctx=None):
        ew = max(1, int(self.p.blending_edge_width_px))
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.rectangle(mask, (x, y), (x+w, y+h), 255, ew)
        if ctx is not None:
            edges = ctx.get("edges")
            if edges is None:
                gray = ctx.get("gray")
                if gray is None:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    ctx["gray"] = gray
                edges = cv2.Sobel(gray, cv2.CV_64F, 1, 1)
                ctx["edges"] = edges
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Sobel(gray, cv2.CV_64F, 1, 1)
        border_pixels = edges[mask == 255]
        return float(np.mean(np.abs(border_pixels)) / 255.0) if len(border_pixels) else 0.0

    def _color_mismatch(self, roi, full, x, y, w, h, ctx=None):
        H, W = full.shape[:2]
        # In tight crops where face dominates image (> 40% area), background comparison is invalid
        if (w * h) / float(H * W) > 0.40:
            return 0.0

        bg_mask = np.ones((H, W), dtype=bool)
        bg_mask[y:y+h, x:x+w] = False
        if not bg_mask.any():
            return 0.0

        if ctx is not None:
            full_gray = ctx.get("gray")
            if full_gray is None:
                full_gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
                ctx["gray"] = full_gray
        else:
            full_gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
        bg_pixels = full_gray[bg_mask]
        high_lum_ratio = np.count_nonzero(bg_pixels > 225) / float(len(bg_pixels))
        is_studio = (high_lum_ratio > 0.35) or (float(np.std(bg_pixels)) < 25.0)

        if is_studio:
            # On a studio backdrop, comparing face to white wall is invalid.
            # Check adjacent neck/chest skin below chin for donor mismatch instead.
            neck_y1 = min(y + h, H - 1)
            neck_y2 = min(y + int(h * 1.5), H)
            neck_x1 = max(x + int(w * 0.2), 0)
            neck_x2 = min(x + int(w * 0.8), W)

            if neck_y2 > neck_y1 and neck_x2 > neck_x1:
                neck_roi = full[neck_y1:neck_y2, neck_x1:neck_x2]
                hsv_neck = cv2.cvtColor(neck_roi, cv2.COLOR_BGR2HSV)
                lower_skin = np.array([0, 20, 70], dtype=np.uint8)
                upper_skin = np.array([25, 255, 255], dtype=np.uint8)
                neck_skin_mask = cv2.inRange(hsv_neck, lower_skin, upper_skin)
                skin_count = np.count_nonzero(neck_skin_mask)
                total_neck = neck_roi.shape[0] * neck_roi.shape[1]

                if skin_count > (total_neck * 0.20) and skin_count > 100:
                    face_lab = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab).astype(float)
                    neck_lab = cv2.cvtColor(neck_roi, cv2.COLOR_BGR2Lab).astype(float)
                    face_mean = face_lab.mean(axis=(0, 1))
                    neck_mean = neck_lab[neck_skin_mask > 0].mean(axis=0)
                    return float(np.linalg.norm(face_mean - neck_mean))

            return 0.0

        face_lab = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab).astype(float)
        if ctx is not None:
            full_lab = ctx.get("full_lab")
            if full_lab is None:
                full_lab = cv2.cvtColor(full, cv2.COLOR_BGR2Lab).astype(float)
                ctx["full_lab"] = full_lab
        else:
            full_lab = cv2.cvtColor(full, cv2.COLOR_BGR2Lab).astype(float)
        face_mean = face_lab.mean(axis=(0, 1))
        bg_mean = full_lab[bg_mask].mean(axis=0)
        return float(np.linalg.norm(face_mean - bg_mean))

    def _noise_ratio(self, roi, full, x, y, w, h, ctx=None):
        H, W = full.shape[:2]
        face_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(float)
        face_noise = cv2.Laplacian(face_gray, cv2.CV_64F).var()

        if ctx is not None:
            full_lap = ctx.get("full_lap")
            if full_lap is None:
                full_gray = ctx.get("gray")
                if full_gray is None:
                    full_gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
                    ctx["gray"] = full_gray
                full_lap = cv2.Laplacian(full_gray.astype(float), cv2.CV_64F)
                ctx["full_lap"] = full_lap
        else:
            full_gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY).astype(float)
            full_lap = cv2.Laplacian(full_gray, cv2.CV_64F)
        bg_mask = np.ones((H, W), dtype=bool)
        # Exclude face region plus a 2px margin so Laplacian doesn't straddle the face border
        y1 = max(0, y - 2)
        y2 = min(H, y + h + 2)
        x1 = max(0, x - 2)
        x2 = min(W, x + w + 2)
        bg_mask[y1:y2, x1:x2] = False
        if not bg_mask.any():
            return 1.0
        bg_noise = float(full_lap[bg_mask].var())

        if bg_noise < 15.0 or face_noise < 15.0:
            return 1.0

        return _safe_div(face_noise, bg_noise, 1.0)

    def _symmetry_score(self, roi):
        h, w = roi.shape[:2]
        if w < 2 or h < 1:
            return 0.0
        left = roi[:, :w//2]
        right = cv2.flip(roi[:, w//2:], 1)
        min_w = min(left.shape[1], right.shape[1])
        if min_w == 0:
            return 0.0
        left, right = left[:, :min_w], right[:, :min_w]
        diff = np.abs(left.astype(float) - right.astype(float))
        return float(diff.mean() / 255.0)

    def _ela_analysis(self, roi: np.ndarray, quality: int = 90) -> float:
        """
        Error Level Analysis (ELA).
        Re-compresses ROI at specified quality and checks error distribution.
        Manipulated, spliced, or synthetic regions typically display abnormal error variance.
        """
        if roi.size == 0 or min(roi.shape[:2]) < 8:
            return 0.0
        success, encoded = cv2.imencode('.jpg', roi, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not success:
            return 0.0
        resaved = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if resaved is None:
            return 0.0
        diff = cv2.absdiff(roi, resaved).astype(np.float64)
        diff_mean = np.mean(diff)
        diff_std = np.std(diff)
        ela_metric = min((diff_mean * 2.0 + diff_std * 3.0) / 40.0, 1.0)
        return float(np.clip(ela_metric, 0.0, 1.0))

    def _pore_visibility(self, roi: np.ndarray) -> float:
        """
        Multi-scale frequency analysis for natural skin micro-texture / pore visibility.
        Natural skin has fine micro-texture in high frequencies; GANs smooth or hallucinate.
        Returns a score in [0.0, 1.0], where higher = more natural micro-texture detected.
        """
        if roi.size == 0 or min(roi.shape[:2]) < 16:
            return 0.5
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Difference of Gaussians (DoG) for high-frequency micro-texture band
        g1 = cv2.GaussianBlur(gray, (3, 3), 0.5)
        g2 = cv2.GaussianBlur(gray, (7, 7), 1.5)
        dog = cv2.absdiff(g1, g2).astype(np.float64)
        texture_energy = np.var(dog)
        score = min(texture_energy / 8.0, 1.0)
        return float(np.clip(score, 0.0, 1.0))

    def _teeth_detail(self, roi: np.ndarray) -> float:
        """
        Analyzes teeth detail in the mouth region.
        Deepfakes frequently produce merged, blurred, or textureless teeth.
        Returns score in [0.0, 1.0], where higher = well-defined teeth or neutral if mouth closed.
        """
        h, w = roi.shape[:2]
        if h < 20 or w < 20:
            return 0.85
        mouth_y1, mouth_y2 = int(h * 0.65), int(h * 0.95)
        mouth_x1, mouth_x2 = int(w * 0.25), int(w * 0.75)
        mouth = roi[mouth_y1:mouth_y2, mouth_x1:mouth_x2]
        if mouth.size == 0:
            return 0.85

        gray_mouth = cv2.cvtColor(mouth, cv2.COLOR_BGR2GRAY)
        hsv_mouth = cv2.cvtColor(mouth, cv2.COLOR_BGR2HSV)
        is_monochrome = float(np.mean(hsv_mouth[:, :, 1])) < 12.0
        if is_monochrome:
            return 0.85

        # Teeth are desaturated and high brightness; fair skin and lips have higher saturation
        teeth_mask = (hsv_mouth[:, :, 1] < 35) & (gray_mouth > 175)
        teeth_pixel_count = np.count_nonzero(teeth_mask)
        mouth_area = mouth.shape[0] * mouth.shape[1]
        teeth_ratio = teeth_pixel_count / max(mouth_area, 1)

        if teeth_ratio < 0.04:
            return 0.85

        sobel_x = cv2.Sobel(gray_mouth, cv2.CV_64F, 1, 0, ksize=3)
        teeth_edges = np.abs(sobel_x)[teeth_mask]
        if len(teeth_edges) == 0:
            return 0.85
        edge_strength = float(np.mean(teeth_edges))
        detail_score = min(edge_strength / 20.0, 1.0)
        return float(np.clip(detail_score, 0.0, 1.0))

