//! Pure Rust port of `security_core.py`.

#![forbid(unsafe_code)]

use regex::Regex;
use serde_json::{Map, Value, json};
use std::sync::OnceLock;

const DANGEROUS_PATTERNS: &[&str] = &[
    r"\.\.",
    r"[/\\]",
    r"[\x00-\x1f]",
    r#"[<>:\"|?*]"#,
    r"^(CON|PRN|AUX|NUL|COM\d|LPT\d)(\.|$)",
];

const BLOCKED_EXTS: &[&str] = &[
    ".exe", ".bat", ".cmd", ".com", ".msi", ".scr", ".pif", ".vbs", ".vbe", ".js", ".jse", ".wsf",
    ".wsh", ".ps1", ".py", ".sh", ".bash", ".php", ".asp", ".aspx", ".jsp", ".dll", ".sys", ".cpl",
    ".inf", ".reg",
];

const INJECTION_PATTERNS: &[&str] = &[
    r"<script[^>]*>",
    r"javascript\s*:",
    r"on\w+\s*=",
    r"(\b(union|select|insert|update|delete|drop|alter)\b.*\b(from|into|table|set)\b)",
    r";\s*(ls|cat|rm|wget|curl|nc|bash)\b",
    r"\$\(.*\)",
    r"`.*`",
    r"\{\{.*\}\}",
    r"%\{.*\}",
    r"__proto__",
    r"constructor\s*\[",
];

const ALLOWED_KEYS: &[&str] = &[
    "file_hash",
    "media_type",
    "original_verdict",
    "corrected_verdict",
    "module_scores",
    "flags",
    "manipulation_type",
];

fn compile_ci(patterns: &[&str]) -> Vec<Regex> {
    patterns
        .iter()
        .filter_map(|p| Regex::new(&format!("(?i){p}")).ok())
        .collect()
}

fn dangerous_regexes() -> &'static [Regex] {
    static R: OnceLock<Vec<Regex>> = OnceLock::new();
    R.get_or_init(|| compile_ci(DANGEROUS_PATTERNS))
}

fn injection_regexes() -> &'static [Regex] {
    static R: OnceLock<Vec<Regex>> = OnceLock::new();
    R.get_or_init(|| compile_ci(INJECTION_PATTERNS))
}

fn ctrl_strip_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"[\x00-\x08\x0b\x0c\x0e-\x1f]").unwrap_or_else(|_| unreachable!()))
}

fn mod_key_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"^[a-zA-Z_][a-zA-Z0-9_]*$").unwrap_or_else(|_| unreachable!()))
}

fn flag_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"^[a-zA-Z0-9_:. -]+$").unwrap_or_else(|_| unreachable!()))
}

/// Match Python's `os.path.splitext(filename)[1]` (POSIX semantics).
fn posix_ext(filename: &str) -> &str {
    let base = filename.rsplit('/').next().unwrap_or(filename);
    let Some(dot) = base.rfind('.') else {
        return "";
    };
    if base[..dot].bytes().all(|b| b == b'.') {
        ""
    } else {
        &base[dot..]
    }
}

fn py_str_list(items: &[&str]) -> String {
    let inner: Vec<String> = items.iter().map(|s| format!("'{s}'")).collect();
    format!("[{}]", inner.join(", "))
}

fn res_bool_str(ok: bool, msg: &str) -> Value {
    json!({"$tuple": [ok, msg]})
}

/// Port of `check_filename_and_extension` (`security_core.py:80`).
pub fn check_filename_and_extension(filename: String) -> Result<Value, String> {
    for (pat, re) in DANGEROUS_PATTERNS.iter().zip(dangerous_regexes()) {
        if re.is_match(&filename) {
            return Ok(res_bool_str(
                false,
                &format!("Dangerous filename pattern: {pat}"),
            ));
        }
    }
    if filename.chars().count() > 255 {
        return Ok(res_bool_str(false, "Filename too long (max 255 chars)"));
    }
    let ext = posix_ext(&filename).to_lowercase();
    if BLOCKED_EXTS.contains(&ext.as_str()) {
        return Ok(res_bool_str(
            false,
            &format!("Blocked file extension: {ext}"),
        ));
    }
    let lower = filename.to_lowercase();
    let parts: Vec<&str> = lower.split('.').collect();
    if parts.len() > 2 {
        for part in &parts[1..parts.len() - 1] {
            let token = format!(".{part}");
            if token != ".com" && BLOCKED_EXTS.contains(&token.as_str()) {
                return Ok(res_bool_str(
                    false,
                    &format!("Blocked extension in filename: {token}"),
                ));
            }
        }
    }
    Ok(res_bool_str(true, "ok"))
}

/// Port of `check_header_safety` (`security_core.py:96`).
pub fn check_header_safety(header: Vec<u8>, filename: String) -> Result<Value, String> {
    let ext = posix_ext(&filename).to_lowercase();
    let bad_fmt = || {
        res_bool_str(
            false,
            &format!("File content does not match {ext} format (possible disguised file)"),
        )
    };
    let magics: Option<&[&[u8]]> = match ext.as_str() {
        ".jpg" | ".jpeg" => Some(&[b"\xff\xd8\xff"]),
        ".png" => Some(&[b"\x89PNG\r\n\x1a\n"]),
        ".bmp" => Some(&[b"BM"]),
        ".tiff" => Some(&[b"II\x2a\x00", b"MM\x00\x2a"]),
        ".mkv" | ".webm" => Some(&[b"\x1a\x45\xdf\xa3"]),
        ".mp3" => Some(&[
            b"\xff\xfb",
            b"\xff\xf3",
            b"\xff\xf2",
            b"\xff\xfa",
            b"\xff\xe3",
            b"ID3",
        ]),
        ".flac" => Some(&[b"fLaC"]),
        ".ogg" => Some(&[b"OggS"]),
        ".aac" => Some(&[b"\xff\xf1", b"\xff\xf9"]),
        _ => None,
    };
    match ext.as_str() {
        ".mp4" | ".m4a" => {
            if header.len() < 8 || &header[4..8] != b"ftyp" {
                return Ok(bad_fmt());
            }
        }
        ".mov" => {
            let valid = [b"ftyp", b"moov", b"mdat", b"wide", b"free"];
            if header.len() < 8 || !valid.iter().any(|m| &header[4..8] == *m) {
                return Ok(bad_fmt());
            }
        }
        ".webp" | ".avi" | ".wav" => {
            let sub: &[u8] = match ext.as_str() {
                ".webp" => b"WEBP",
                ".avi" => b"AVI ",
                _ => b"WAVE",
            };
            if header.len() < 12 || &header[..4] != b"RIFF" || &header[8..12] != sub {
                return Ok(bad_fmt());
            }
        }
        _ => {
            if let Some(list) = magics
                && !list.iter().any(|m| header.starts_with(m))
            {
                return Ok(bad_fmt());
            }
        }
    }
    if header.starts_with(b"MZ") {
        return Ok(res_bool_str(
            false,
            "File is a Windows executable (PE format)",
        ));
    }
    if header.starts_with(b"\x7fELF") {
        return Ok(res_bool_str(
            false,
            "File is a Linux executable (ELF format)",
        ));
    }
    Ok(res_bool_str(true, "ok"))
}

fn field_max_len(field: &str) -> usize {
    match field {
        "file_hash" => 128,
        "media_type" | "original_verdict" | "corrected_verdict" => 20,
        "manipulation_type" => 50,
        _ => 500,
    }
}

fn allowed_values(field: &str) -> Option<&'static [&'static str]> {
    match field {
        "media_type" => Some(&["audio", "image", "unknown", "video"]),
        "corrected_verdict" => Some(&["authentic", "deepfake"]),
        "original_verdict" => Some(&[
            "authentic",
            "deepfake",
            "error",
            "inconclusive",
            "suspicious",
        ]),
        "manipulation_type" => Some(&[
            "attribute_editing",
            "background_manipulation",
            "face_reenactment",
            "face_swap",
            "full_synthesis",
            "lip_sync",
            "text_to_speech",
            "unknown",
            "voice_clone",
        ]),
        _ => None,
    }
}

fn sanitize_string(val: &Value, field: &str) -> Result<String, String> {
    let Some(s) = val.as_str() else {
        return Err(format!("Field '{field}' must be a string"));
    };
    let max_len = field_max_len(field);
    if s.chars().count() > max_len {
        return Err(format!("Field '{field}' exceeds max length {max_len}"));
    }
    if s.contains('\0') {
        return Err(format!("Null bytes in field '{field}'"));
    }
    if injection_regexes().iter().any(|re| re.is_match(s)) {
        return Err(format!("Potential injection in '{field}'"));
    }
    if let Some(allowed) = allowed_values(field)
        && !allowed.contains(&s)
    {
        return Err(format!(
            "Invalid value for '{field}'. Allowed: {}",
            allowed.join(", ")
        ));
    }
    Ok(ctrl_strip_re().replace_all(s, "").into_owned())
}

fn validate_scores(val: &Value) -> Result<Map<String, Value>, String> {
    let Some(obj) = val.as_object() else {
        return Err("module_scores must be a dict".into());
    };
    if obj.len() > 20 {
        return Err("Too many module score entries (max 20)".into());
    }
    let mut out = Map::new();
    for (k, v) in obj {
        if k.chars().count() > 50 {
            return Err(format!("Invalid module score key: '{k}'"));
        }
        if !mod_key_re().is_match(k) {
            return Err(format!("Module key contains invalid characters: {k}"));
        }
        if v.is_boolean() {
            return Err(format!("Module score '{k}' must be a number, not boolean"));
        }
        let fval = match v {
            Value::Number(n) => n.as_f64(),
            Value::String(s) => s.trim().parse::<f64>().ok(),
            _ => None,
        }
        .ok_or_else(|| format!("Module score '{k}' must be a number"))?;
        if !(0.0..=1.0).contains(&fval) {
            return Err(format!("Module score '{k}' must be between 0.0 and 1.0"));
        }
        out.insert(
            k.clone(),
            json!((fval * 1_000_000.0).round_ties_even() / 1_000_000.0),
        );
    }
    Ok(out)
}

fn validate_flags(val: &Value) -> Result<Vec<Value>, String> {
    let Some(arr) = val.as_array() else {
        return Err("flags must be a list".into());
    };
    if arr.len() > 50 {
        return Err("Too many flags (max 50)".into());
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(s) = item.as_str() else {
            return Err("Each flag must be a string".into());
        };
        let prefix: String = s.chars().take(20).collect();
        if s.chars().count() > 100 {
            return Err(format!("Flag too long: {prefix}..."));
        }
        if !flag_re().is_match(s) {
            return Err(format!("Flag contains invalid characters: {prefix}..."));
        }
        out.push(Value::String(s.to_string()));
    }
    Ok(out)
}

fn fail_payload(msg: String) -> Value {
    json!({"$tuple": [false, {}, msg]})
}

/// Port of `validate_feedback_payload` (`security_core.py:172`).
pub fn validate_feedback_payload(data: Value) -> Result<Value, String> {
    let Some(obj) = data.as_object() else {
        return Ok(fail_payload("Request body must be a JSON object".into()));
    };
    let mut unknown: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !ALLOWED_KEYS.contains(k))
        .collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        return Ok(fail_payload(format!(
            "Unknown fields: {}",
            py_str_list(&unknown)
        )));
    }
    let required = [
        "file_hash",
        "original_verdict",
        "corrected_verdict",
        "module_scores",
    ];
    let missing: Vec<&str> = required
        .iter()
        .copied()
        .filter(|k| !obj.contains_key(*k))
        .collect();
    if !missing.is_empty() {
        return Ok(fail_payload(format!(
            "Missing required fields: {}",
            py_str_list(&missing)
        )));
    }

    let mut sanitized = Map::new();
    for field in [
        "file_hash",
        "media_type",
        "original_verdict",
        "corrected_verdict",
        "manipulation_type",
    ] {
        if let Some(raw) = obj.get(field) {
            let val = match sanitize_string(raw, field) {
                Ok(v) => v,
                Err(e) => return Ok(fail_payload(e)),
            };
            if field == "file_hash" && val.trim().is_empty() {
                return Ok(fail_payload("Field 'file_hash' cannot be empty".into()));
            }
            sanitized.insert(field.into(), Value::String(val));
        }
    }

    let scores = match validate_scores(&obj["module_scores"]) {
        Ok(s) if !s.is_empty() => s,
        Ok(_) => return Ok(fail_payload("module_scores cannot be empty".into())),
        Err(e) => return Ok(fail_payload(e)),
    };
    sanitized.insert("module_scores".into(), Value::Object(scores));

    let flags = match obj.get("flags") {
        Some(raw) => match validate_flags(raw) {
            Ok(f) => f,
            Err(e) => return Ok(fail_payload(e)),
        },
        None => Vec::new(),
    };
    sanitized.insert("flags".into(), Value::Array(flags));
    Ok(json!({"$tuple": [true, sanitized, "ok"]}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filename_and_ext_rules() {
        assert_eq!(
            check_filename_and_extension("photo.com.jpg".into()).expect("ok")["$tuple"][0],
            true
        );
        assert_eq!(
            check_filename_and_extension("img.php.jpg".into()).expect("ok")["$tuple"][0],
            false
        );
        assert_eq!(
            check_filename_and_extension("../evil.jpg".into()).expect("ok")["$tuple"][0],
            false
        );
        assert_eq!(
            check_filename_and_extension("CON.jpg".into()).expect("ok")["$tuple"][0],
            false
        );
    }

    #[test]
    fn header_checks() {
        assert_eq!(
            check_header_safety(b"\xff\xd8\xff\xe0".to_vec(), "a.jpg".into()).expect("ok")["$tuple"]
                [0],
            true
        );
        assert_eq!(
            check_header_safety(b"RIFF0000WAVE".to_vec(), "a.webp".into()).expect("ok")["$tuple"]
                [0],
            false
        );
        assert_eq!(
            check_header_safety(b"MZ\x90\x00".to_vec(), "a.bin".into()).expect("ok")["$tuple"][0],
            false
        );
    }

    #[test]
    fn payload_validation() {
        let ok_p = json!({
            "file_hash": "abc",
            "original_verdict": "suspicious",
            "corrected_verdict": "deepfake",
            "module_scores": {"m1": 0.5}
        });
        assert_eq!(
            validate_feedback_payload(ok_p).expect("ok")["$tuple"][0],
            true
        );

        let bad_bool = json!({
            "file_hash": "abc",
            "original_verdict": "suspicious",
            "corrected_verdict": "deepfake",
            "module_scores": {"m1": true}
        });
        assert_eq!(
            validate_feedback_payload(bad_bool).expect("ok")["$tuple"][0],
            false
        );
    }
}
