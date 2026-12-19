//! Pure Rust port of `gan_math.py`.

#![forbid(unsafe_code)]

use rustfft::{FftPlanner, num_complex::Complex64};
use serde_json::{Value, json};
use std::f64::consts::PI;
use std::sync::OnceLock;

const DIM_ERR: &str = "ValueError: invalid grayscale image dimensions";

fn validate_dims(gray_bytes: &[u8], height: i64, width: i64) -> Result<(usize, usize), String> {
    let (Ok(h), Ok(w)) = (usize::try_from(height), usize::try_from(width)) else {
        return Err(DIM_ERR.into());
    };
    if h == 0 || w == 0 || h.checked_mul(w) != Some(gray_bytes.len()) {
        return Err(DIM_ERR.into());
    }
    Ok((h, w))
}

fn mean_std(vals: &[f64]) -> (f64, f64) {
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (mean, var.sqrt())
}

fn reflect101(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let (n, period) = (len as isize, 2 * (len as isize - 1));
    let m = idx.rem_euclid(period);
    (if m >= n { period - m } else { m }) as usize
}

fn median_in_place(vals: &mut [f64]) -> f64 {
    let mid = vals.len() / 2;
    let hi = *vals.select_nth_unstable_by(mid, f64::total_cmp).1;
    if vals.len() % 2 == 1 {
        return hi;
    }
    let lo = vals[..mid]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    0.5 * (lo + hi)
}

fn dct8_basis() -> &'static [[f64; 8]; 8] {
    static BASIS: OnceLock<[[f64; 8]; 8]> = OnceLock::new();
    BASIS.get_or_init(|| {
        let mut c = [[0.0; 8]; 8];
        for (u, row) in c.iter_mut().enumerate() {
            let alpha = if u == 0 { (0.125_f64).sqrt() } else { 0.5 };
            for (x, cell) in row.iter_mut().enumerate() {
                *cell = alpha * (((2 * x + 1) * u) as f64 * PI / 16.0).cos();
            }
        }
        c
    })
}

/// Port of `fft_and_high_freq` (`gan_math.py:14`).
pub fn fft_and_high_freq(
    gray_bytes: Vec<u8>,
    height: i64,
    width: i64,
    check_fft: bool,
    high_freq_ratio_max: f64,
) -> Result<Value, String> {
    let (h, w) = validate_dims(&gray_bytes, height, width)?;
    let mut buf: Vec<Complex64> = gray_bytes
        .iter()
        .map(|&b| Complex64::new(b as f64, 0.0))
        .collect();

    let mut planner = FftPlanner::<f64>::new();
    let row_fft = planner.plan_fft_forward(w);
    let mut scratch = vec![Complex64::new(0.0, 0.0); row_fft.get_inplace_scratch_len()];
    for row in buf.chunks_exact_mut(w) {
        row_fft.process_with_scratch(row, &mut scratch);
    }

    let col_fft = planner.plan_fft_forward(h);
    scratch.resize(col_fft.get_inplace_scratch_len(), Complex64::new(0.0, 0.0));
    let mut col = vec![Complex64::new(0.0, 0.0); h];
    for c in 0..w {
        for r in 0..h {
            col[r] = buf[r * w + c];
        }
        col_fft.process_with_scratch(&mut col, &mut scratch);
        for r in 0..h {
            buf[r * w + c] = col[r];
        }
    }

    let (crow, ccol) = (h / 2, w / 2);
    let r_sq = (crow.min(ccol) / 3).pow(2);
    let (y0, y1, x0, x1) = (h / 4, 3 * h / 4, w / 4, 3 * w / 4);
    let (cy0, cy1, cx0, cx1) = (
        crow.saturating_sub(2),
        (crow + 2).min(h),
        ccol.saturating_sub(2),
        (ccol + 2).min(w),
    );
    let (mut total_mag, mut hf_energy, mut non_bg) = (0.0_f64, 0.0_f64, 0usize);
    let (mut c_sum, mut c_n, mut p_sum, mut p_sq, mut p_max, mut p_n) =
        (0.0, 0usize, 0.0, 0.0, f64::NEG_INFINITY, 0usize);

    for r in 0..h {
        let (src_r, dr, in_y, in_cy) = (
            (r + h - crow) % h,
            r.abs_diff(crow),
            r >= y0 && r < y1,
            r >= cy0 && r < cy1,
        );
        for c in 0..w {
            let mag = buf[src_r * w + (c + w - ccol) % w].norm();
            total_mag += mag;
            if dr * dr + c.abs_diff(ccol).pow(2) > r_sq {
                hf_energy += mag;
            }
            if matches!(gray_bytes[r * w + c], 16..=239) {
                non_bg += 1;
            }
            if check_fft {
                let lm = 20.0 * (mag + 1.0).ln();
                if in_cy && c >= cx0 && c < cx1 {
                    c_sum += lm;
                    c_n += 1;
                }
                if !(in_y && c >= x0 && c < x1) && lm > 0.0 {
                    p_sum += lm;
                    p_sq += lm * lm;
                    p_max = p_max.max(lm);
                    p_n += 1;
                }
            }
        }
    }

    let mut flags: Vec<&str> = Vec::new();
    let mut fft_score = 0.0_f64;
    if check_fft && p_n > 0 && c_n > 0 {
        let p_mean = p_sum / p_n as f64;
        let p_std = (p_sq / p_n as f64 - p_mean * p_mean).max(0.0).sqrt();
        let c_mean = c_sum / c_n as f64;
        let ratio = if c_mean != 0.0 { p_mean / c_mean } else { 0.0 };
        fft_score = ((ratio - 0.40) / 0.15).clamp(0.0, 1.0);
        if ratio > 0.52 && (p_max - p_mean) / p_std.max(1e-5) > 5.5 {
            flags.push("fft_grid_artifact");
        }
    }

    let hf_ratio = if total_mag != 0.0 {
        let raw = hf_energy / total_mag;
        // Clamp FFT rounding dust on constant images so 1.0 - hf_ratio/0.5 stays exact 1.0.
        if raw < 1e-12 { 0.0 } else { raw }
    } else {
        0.5
    };
    let bg_frac = 1.0 - non_bg as f64 / (h * w) as f64;
    if hf_ratio < high_freq_ratio_max * if bg_frac > 0.3 { 0.6 } else { 1.0 } {
        flags.push("suppressed_high_frequency");
    }
    Ok(json!({"$tuple": [fft_score, 1.0 - (hf_ratio / 0.5).min(1.0), flags]}))
}

/// Port of `checkerboard_score` (`gan_math.py:60`).
pub fn checkerboard_score(gray_bytes: Vec<u8>, height: i64, width: i64) -> Result<Value, String> {
    let (h, w) = validate_dims(&gray_bytes, height, width)?;
    if h < 16 || w < 16 {
        return Ok(json!({"$tuple": [0.0, []]}));
    }
    let (n_rows, n_cols) = (h / 8, w / 8);
    let mut means = Vec::with_capacity(n_rows * n_cols);
    for br in 0..n_rows {
        for bc in 0..n_cols {
            let sum: u64 = (0..8)
                .map(|dr| {
                    let off = (br * 8 + dr) * w + bc * 8;
                    gray_bytes[off..off + 8]
                        .iter()
                        .map(|&b| b as u64)
                        .sum::<u64>()
                })
                .sum();
            means.push(sum as f64 / 64.0);
        }
    }
    let (mean, std_val) = mean_std(&means);
    if std_val < 1e-4 {
        return Ok(json!({"$tuple": [0.0, []]}));
    }
    let corr_sum: f64 = (0..n_rows)
        .flat_map(|br| (0..n_cols).map(move |bc| (br, bc)))
        .map(|(br, bc)| {
            let p = if (br + bc) % 2 == 0 { 1.0 } else { -1.0 };
            p * (means[br * n_cols + bc] - mean)
        })
        .sum();
    let score = (((corr_sum / means.len() as f64).abs() / std_val - 0.25) / 0.5).clamp(0.0, 1.0);
    let flags: Vec<&str> = if score > 0.5 {
        vec!["checkerboard_pattern"]
    } else {
        vec![]
    };
    Ok(json!({"$tuple": [score, flags]}))
}

/// Port of `dct_block_score` (`gan_math.py:85`).
pub fn dct_block_score(gray_bytes: Vec<u8>, height: i64, width: i64) -> Result<Value, String> {
    let (h, w) = validate_dims(&gray_bytes, height, width)?;
    if h < 16 || w < 16 {
        return Ok(json!({"$tuple": [0.0, []]}));
    }
    let (basis, step) = (dct8_basis(), 8.max(h.min(w) / 16));
    let (mut ratios, mut tmp, mut blk, mut ac) =
        (Vec::new(), [[0.0_f64; 8]; 8], [0.0_f64; 64], [0.0_f64; 63]);

    for i in (0..=h - 8).step_by(step) {
        for j in (0..=w - 8).step_by(step) {
            for r in 0..8 {
                let off = (i + r) * w + j;
                for c in 0..8 {
                    blk[r * 8 + c] = gray_bytes[off + c] as f64;
                }
            }
            if mean_std(&blk).1 < 3.0 {
                continue;
            }
            for (r, trow) in tmp.iter_mut().enumerate() {
                for (v, tcell) in trow.iter_mut().enumerate() {
                    *tcell = basis[v]
                        .iter()
                        .enumerate()
                        .map(|(c, &b)| blk[r * 8 + c] * b)
                        .sum();
                }
            }
            let mut k = 0usize;
            for (u, brow) in basis.iter().enumerate() {
                for v in 0..8 {
                    if u != 0 || v != 0 {
                        ac[k] = brow.iter().zip(&tmp).map(|(&b, trow)| b * trow[v]).sum();
                        k += 1;
                    }
                }
            }
            let mean_abs = ac.iter().map(|v| v.abs()).sum::<f64>() / 63.0;
            if mean_abs > 1e-3 {
                ratios.push(mean_std(&ac).1 / mean_abs);
            }
        }
    }

    if ratios.len() < 10 {
        return Ok(json!({"$tuple": [0.0, []]}));
    }
    let avg = ratios.iter().sum::<f64>() / ratios.len() as f64;
    if avg < 1.15 {
        return Ok(json!({"$tuple": [((1.15 - avg) / 0.5).min(1.0), ["dct_coefficient_anomaly"]]}));
    }
    if avg > 3.6 {
        return Ok(
            json!({"$tuple": [((avg - 3.6) / 2.0).min(1.0), ["dct_periodic_frequency_anomaly"]]}),
        );
    }
    Ok(json!({"$tuple": [0.0, []]}))
}

/// Port of `noise_uniformity_score` (`gan_math.py:115`).
pub fn noise_uniformity_score(
    gray_bytes: Vec<u8>,
    height: i64,
    width: i64,
    uniformity_max: f64,
) -> Result<Value, String> {
    let (h, w) = validate_dims(&gray_bytes, height, width)?;
    let block = h.max(w) / 4;
    if block < 8 {
        return Ok(json!({"$tuple": [0.0, []]}));
    }
    let w0 = (-0.5_f64 / 0.64).exp();
    let (k_side, k_mid) = (w0 / (1.0 + 2.0 * w0), 1.0 / (1.0 + 2.0 * w0));

    let mut horiz = vec![0.0_f64; h * w];
    for r in 0..h {
        let off = r * w;
        for c in 0..w {
            let (c0, c2) = (reflect101(c as isize - 1, w), reflect101(c as isize + 1, w));
            horiz[off + c] = k_side * gray_bytes[off + c0] as f64
                + k_mid * gray_bytes[off + c] as f64
                + k_side * gray_bytes[off + c2] as f64;
        }
    }
    let mut res = vec![0.0_f64; h * w];
    for r in 0..h {
        let (r0, r1, r2) = (
            reflect101(r as isize - 1, h) * w,
            r * w,
            reflect101(r as isize + 1, h) * w,
        );
        for c in 0..w {
            res[r1 + c] = gray_bytes[r1 + c] as f64
                - (k_side * horiz[r0 + c] + k_mid * horiz[r1 + c] + k_side * horiz[r2 + c]);
        }
    }

    let (mut sigmas, mut pg, mut pr) = (
        Vec::new(),
        Vec::with_capacity(block * block),
        Vec::with_capacity(block * block),
    );
    for i in (0..=h - block).step_by(block) {
        for j in (0..=w - block).step_by(block) {
            pg.clear();
            pr.clear();
            for r in i..i + block {
                let off = r * w + j;
                pg.extend(gray_bytes[off..off + block].iter().map(|&b| b as f64));
                pr.extend_from_slice(&res[off..off + block]);
            }
            if mean_std(&pg).1 >= 3.0 {
                let med = median_in_place(&mut pr);
                pr.iter_mut().for_each(|v| *v = (*v - med).abs());
                let sigma = 1.4826 * median_in_place(&mut pr);
                if sigma > 0.1 {
                    sigmas.push(sigma);
                }
            }
        }
    }

    if sigmas.len() < 2 {
        return Ok(json!({"$tuple": [0.0, []]}));
    }
    let (mean_s, std_s) = mean_std(&sigmas);
    let uniformity = std_s / mean_s.max(1e-4);
    let score = ((uniformity - 0.5) / 0.8).clamp(0.0, 1.0);
    let flags: Vec<&str> = if uniformity > uniformity_max && score > 0.5 {
        vec!["noise_pattern_inconsistency"]
    } else {
        vec![]
    };
    Ok(json!({"$tuple": [score, flags]}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_dimensions() {
        assert!(checkerboard_score(vec![0; 9], 0, 3).is_err());
        assert!(fft_and_high_freq(vec![0; 9], 4, 4, true, 0.25).is_err());
        assert!(dct_block_score(vec![0; 9], -1, 3).is_err());
        assert!(noise_uniformity_score(vec![0; 9], 2, 2, 0.3).is_err());
    }

    #[test]
    fn detects_checkerboard() {
        let mut buf = vec![0u8; 64 * 64];
        for r in 0..64 {
            for c in 0..64 {
                if ((r / 8) + (c / 8)) % 2 == 0 {
                    buf[r * 64 + c] = 255;
                }
            }
        }
        let out = checkerboard_score(buf, 64, 64).expect("valid");
        assert!(out["$tuple"][0].as_f64().expect("score") > 0.9);
        assert_eq!(out["$tuple"][1][0], "checkerboard_pattern");
    }

    #[test]
    fn uniform_and_tiny_images_safe() {
        let uni = vec![128u8; 32 * 32];
        assert_eq!(
            checkerboard_score(uni.clone(), 32, 32).expect("ok")["$tuple"][0],
            0.0
        );
        assert_eq!(
            dct_block_score(uni.clone(), 32, 32).expect("ok")["$tuple"][0],
            0.0
        );
        assert_eq!(
            noise_uniformity_score(uni, 32, 32, 0.3).expect("ok")["$tuple"][0],
            0.0
        );
        assert_eq!(
            dct_block_score(vec![1u8; 9], 3, 3).expect("ok")["$tuple"][0],
            0.0
        );
    }

    #[test]
    fn median_odd_and_even() {
        assert_eq!(median_in_place(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median_in_place(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
    }
}
