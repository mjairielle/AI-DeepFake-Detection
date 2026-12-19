"""Pure grayscale image math extracted from GANArtifactAnalyzer for Rust porting."""
from typing import List, Tuple

import cv2
import numpy as np


def _to_gray(gray_bytes: bytes, height: int, width: int) -> np.ndarray:
    if height <= 0 or width <= 0 or len(gray_bytes) != height * width:
        raise ValueError("invalid grayscale image dimensions")
    return np.frombuffer(gray_bytes, dtype=np.uint8).reshape((height, width)).astype(np.float64)


def fft_and_high_freq(
    gray_bytes: bytes,
    height: int,
    width: int,
    check_fft: bool,
    high_freq_ratio_max: float,
) -> Tuple[float, float, List[str]]:
    gray = _to_gray(gray_bytes, height, width)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    flags: List[str] = []

    fft_score = 0.0
    if check_fft:
        magnitude = 20.0 * np.log(mag + 1.0)
        center = magnitude[max(0, height // 2 - 2):height // 2 + 2, max(0, width // 2 - 2):width // 2 + 2]
        periphery = magnitude.copy()
        periphery[height // 4:3 * height // 4, width // 4:3 * width // 4] = 0.0
        p = periphery[periphery > 0.0]
        if len(p) > 0 and center.size > 0:
            p_mean = float(p.mean())
            p_max = float(p.max())
            p_std = float(p.std())
            c_mean = float(center.mean())
            ratio = p_mean / c_mean if c_mean != 0.0 else 0.0
            spike_metric = (p_max - p_mean) / max(p_std, 1e-5)
            fft_score = float(min(max(0.0, (ratio - 0.40) / 0.15), 1.0))
            if ratio > 0.52 and spike_metric > 5.5:
                flags.append("fft_grid_artifact")

    crow, ccol = height // 2, width // 2
    total = float(mag.sum())
    r = min(crow, ccol) // 3
    y, x = np.ogrid[:height, :width]
    mask = ((y - crow) ** 2 + (x - ccol) ** 2) > r ** 2
    hf_energy = float(mag[mask].sum())
    hf_ratio = hf_energy / total if total != 0.0 else 0.5

    non_bg = np.count_nonzero((gray > 15.0) & (gray < 240.0))
    bg_fraction = 1.0 - (non_bg / float(height * width))
    effective_min = high_freq_ratio_max * (0.6 if bg_fraction > 0.3 else 1.0)
    if hf_ratio < effective_min:
        flags.append("suppressed_high_frequency")
    hf_score = float(1.0 - min(hf_ratio / 0.5, 1.0))
    return fft_score, hf_score, flags


def checkerboard_score(gray_bytes: bytes, height: int, width: int) -> Tuple[float, List[str]]:
    gray = _to_gray(gray_bytes, height, width)
    block = 8
    if height < 2 * block or width < 2 * block:
        return 0.0, []

    n_rows = height // block
    n_cols = width // block
    block_means = gray[:n_rows * block, :n_cols * block].reshape(
        n_rows, block, n_cols, block
    ).mean(axis=(1, 3))

    i_idx, j_idx = np.ogrid[:n_rows, :n_cols]
    parity = (-1.0) ** (i_idx + j_idx)
    centered = block_means - block_means.mean()
    std_val = float(np.std(block_means))
    if std_val < 1e-4:
        return 0.0, []

    checker_corr = abs(float(np.mean(parity * centered))) / std_val
    score = float(min(max(0.0, (checker_corr - 0.25) / 0.5), 1.0))
    flags = ["checkerboard_pattern"] if score > 0.5 else []
    return score, flags


def dct_block_score(gray_bytes: bytes, height: int, width: int) -> Tuple[float, List[str]]:
    gray = _to_gray(gray_bytes, height, width)
    block = 8
    if height < block * 2 or width < block * 2:
        return 0.0, []

    ratios = []
    step = max(block, min(height, width) // 16)
    for i in range(0, height - block + 1, step):
        for j in range(0, width - block + 1, step):
            blk = gray[i:i + block, j:j + block].astype(np.float32)
            if float(np.std(blk)) < 3.0:
                continue
            dct_blk = cv2.dct(blk)
            ac_vals = dct_blk.flatten()[1:]
            mean_ac = float(np.mean(np.abs(ac_vals)))
            if mean_ac > 1e-3:
                ratios.append(float(np.std(ac_vals)) / mean_ac)

    if len(ratios) < 10:
        return 0.0, []

    avg_ratio = float(np.mean(ratios))
    if avg_ratio < 1.15:
        return float(min((1.15 - avg_ratio) / 0.5, 1.0)), ["dct_coefficient_anomaly"]
    if avg_ratio > 3.6:
        return float(min((avg_ratio - 3.6) / 2.0, 1.0)), ["dct_periodic_frequency_anomaly"]
    return 0.0, []


def noise_uniformity_score(
    gray_bytes: bytes,
    height: int,
    width: int,
    uniformity_max: float,
) -> Tuple[float, List[str]]:
    gray = _to_gray(gray_bytes, height, width)
    block = max(height, width) // 4
    if block < 8:
        return 0.0, []

    blurred = cv2.GaussianBlur(gray, (3, 3), 0.8)
    res = gray - blurred

    sigmas = []
    for i in range(0, height - block + 1, block):
        for j in range(0, width - block + 1, block):
            patch_gray = gray[i:i + block, j:j + block]
            if float(patch_gray.std()) < 3.0:
                continue
            patch_res = res[i:i + block, j:j + block]
            mad = float(np.median(np.abs(patch_res - float(np.median(patch_res)))))
            sigma = 1.4826 * mad
            if sigma > 0.1:
                sigmas.append(sigma)

    if len(sigmas) < 2:
        return 0.0, []

    mean_sigma = float(np.mean(sigmas))
    std_sigma = float(np.std(sigmas))
    uniformity = std_sigma / max(mean_sigma, 1e-4)
    score = float(min(max(0.0, (uniformity - 0.5) / 0.8), 1.0))
    flags = ["noise_pattern_inconsistency"] if (uniformity > uniformity_max and score > 0.5) else []
    return score, flags
# >>> rust-anything: gan-math-rs is on. `rust-anything disable ./rust/gan-math-rs` removes this block.
def _rust_anything_gan_math_rs():
    import importlib, os, sys
    mode = os.environ.get("RUST_ANYTHING_MODE")
    if mode == "old" or os.environ.get("RUST_ANYTHING_UNIT_GAN_MATH") == "original":
        return
    at = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "./rust/gan-math-rs/python"))
    sys.path.insert(0, at)
    try:
        native = importlib.import_module("gan_math_rs")
    except ImportError:
        if mode == "new":
            raise
        return
    finally:
        sys.path.remove(at)
    globals().update({name: getattr(native, name) for name in ["fft_and_high_freq", "checkerboard_score", "dct_block_score", "noise_uniformity_score"]})


_rust_anything_gan_math_rs()
del _rust_anything_gan_math_rs
# <<< rust-anything: gan-math-rs
