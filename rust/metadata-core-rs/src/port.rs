//! Pure Rust port of `metadata_core.py`.

#![forbid(unsafe_code)]

use serde_json::{Value, json};

fn decode_utf8_ignore(mut bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    while !bytes.is_empty() {
        match std::str::from_utf8(bytes) {
            Ok(valid) => {
                out.push_str(valid);
                break;
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if valid_up_to > 0
                    && let Ok(prefix) = std::str::from_utf8(&bytes[..valid_up_to])
                {
                    out.push_str(prefix);
                }
                let skip = e.error_len().unwrap_or(1);
                bytes = &bytes[(valid_up_to + skip).min(bytes.len())..];
            }
        }
    }
    out
}

fn is_sig_delim(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '"' | '\'' | '<' | '>' | '{' | '}' | '[' | ']' | '=' | ':'
        )
}

fn contains_bounded(text: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = text[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        let left_ok = text[..idx].chars().next_back().is_none_or(is_sig_delim);
        let right_ok = text[end..].chars().next().is_none_or(is_sig_delim);
        if left_ok && right_ok {
            return true;
        }
        let step = text[idx..].chars().next().map_or(1, char::len_utf8);
        start = idx + step;
    }
    false
}

/// Port of `analyze_jpeg_structure` (`metadata_core.py:6`).
pub fn analyze_jpeg_structure(data: Vec<u8>, check_quant_tables: bool) -> Result<Value, String> {
    if data.len() < 4 || &data[..2] != b"\xff\xd8" {
        return Ok(json!({"$tuple": [0.0, []]}));
    }
    let n = data.len();
    let mut pos = 2usize;
    let mut dqt_count = 0usize;
    let mut eoi_pos: Option<usize> = None;

    while pos + 1 < n {
        if data[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < n && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= n {
            break;
        }
        let marker = data[pos];
        pos += 1;
        if marker == 0xD9 {
            eoi_pos = Some(pos);
            break;
        }
        if marker == 0xDA {
            eoi_pos = Some(
                data[pos..]
                    .windows(2)
                    .position(|w| w == b"\xff\xd9")
                    .map_or(n, |i| pos + i + 2),
            );
            break;
        }
        if matches!(marker, 0x00 | 0x01 | 0xD0..=0xD8) {
            continue;
        }
        if pos + 2 > n {
            break;
        }
        let seg_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        if seg_len < 2 {
            break;
        }
        if marker == 0xDB {
            dqt_count += 1;
        }
        pos += seg_len;
    }

    if let Some(end) = eoi_pos
        && data[end..].windows(2).any(|w| w == b"\xff\xd8")
    {
        return Ok(json!({"$tuple": [0.6, ["multiple_jpeg_headers"]]}));
    }
    if check_quant_tables && dqt_count > 2 {
        return Ok(json!({"$tuple": [0.5, ["multiple_quantization_tables"]]}));
    }
    Ok(json!({"$tuple": [0.0, []]}))
}

/// Port of `scan_ai_signatures` (`metadata_core.py:49`).
pub fn scan_ai_signatures(
    blob: Vec<u8>,
    is_audio: bool,
    known_signatures: Vec<String>,
) -> Result<Value, String> {
    let text = decode_utf8_ignore(&blob).to_lowercase();
    for sig in known_signatures {
        if sig == "rvc" && !is_audio {
            continue;
        }
        let readable = sig.replace(['_', '-'], " ");
        let hit = if sig.chars().count() <= 4 {
            contains_bounded(&text, &sig)
        } else {
            text.contains(&readable) || text.contains(&sig)
        };
        if hit {
            return Ok(json!({"$tuple": [0.85, [format!("ai_signature_found: {sig}")]]}));
        }
    }
    Ok(json!({"$tuple": [0.0, []]}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jpeg_markers_ignore_embedded_thumbnail() {
        let thumb = b"\xff\xd8\xff\xfe\x00\x06\xff\xd8\xff\xd9\xff\xda\x00\x02sc\xff\xd9";
        assert_eq!(
            analyze_jpeg_structure(thumb.to_vec(), true).expect("ok")["$tuple"][0],
            0.0
        );
        let double = b"\xff\xd8\xff\xda\x00\x02sc\xff\xd9\x00\xff\xd8";
        assert_eq!(
            analyze_jpeg_structure(double.to_vec(), true).expect("ok")["$tuple"][1][0],
            "multiple_jpeg_headers"
        );
    }

    #[test]
    fn drops_invalid_utf8_like_python_ignore() {
        let blob = b"\xff\xfe\x80mid\xffjourney_v6".to_vec();
        let out = scan_ai_signatures(blob, false, vec!["midjourney_v6".into()]).expect("ok");
        assert_eq!(out["$tuple"][0], 0.85);
    }

    #[test]
    fn rvc_only_for_audio_and_bounded() {
        let sigs = vec!["rvc".into()];
        assert_eq!(
            scan_ai_signatures(b" rvc ".to_vec(), false, sigs.clone()).expect("ok")["$tuple"][0],
            0.0
        );
        assert_eq!(
            scan_ai_signatures(b" rvc ".to_vec(), true, sigs.clone()).expect("ok")["$tuple"][0],
            0.85
        );
        assert_eq!(
            scan_ai_signatures(b"xrvcx".to_vec(), true, sigs).expect("ok")["$tuple"][0],
            0.0
        );
    }
}
