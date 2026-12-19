//! Pure Rust port of `pattern_math.py`.

#![forbid(unsafe_code)]

use serde_json::{Value, json};
use std::collections::HashSet;

fn py_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(o) if o.len() == 1 && o.contains_key("$num") => "float",
        Value::Object(_) => "dict",
    }
}

fn as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::Object(o) if o.len() == 1 => match o.get("$num").and_then(Value::as_str) {
            Some("-0") => Some(-0.0),
            Some("Infinity") => Some(f64::INFINITY),
            Some("-Infinity") => Some(f64::NEG_INFINITY),
            Some("NaN") => Some(f64::NAN),
            _ => None,
        },
        _ => None,
    }
}

fn py_falsy(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
    }
}

/// Port of `find_best_pattern` (`pattern_math.py:7`).
pub fn find_best_pattern(
    module_scores: serde_json::Value,
    patterns: serde_json::Value,
    threshold: f64,
) -> Result<Option<serde_json::Value>, String> {
    if py_falsy(&module_scores) || py_falsy(&patterns) {
        return Ok(None);
    }
    let Some(q_obj) = module_scores.as_object() else {
        return Err(format!(
            "AttributeError: '{}' object has no attribute 'keys'",
            py_type_name(&module_scores)
        ));
    };
    let patterns = match patterns {
        Value::Array(a) => a,
        Value::String(s) => s.chars().map(|c| Value::String(c.to_string())).collect(),
        other => {
            return Err(format!(
                "TypeError: '{}' object is not iterable",
                py_type_name(&other)
            ));
        }
    };

    let mut q_sum = 0.0_f64;
    let mut q_norm_sq = 0.0_f64;
    for v in q_obj.values() {
        let fv = as_f64(v).ok_or_else(|| "TypeError: score must be numeric".to_string())?;
        q_sum += fv;
        q_norm_sq += fv * fv;
    }
    let q_norm = q_norm_sq.sqrt();
    if (q_sum / q_obj.len() as f64) < 0.20 && q_norm < 0.25 {
        return Ok(None);
    }

    let mut best_sim = 0.0_f64;
    let mut best_match: Option<&serde_json::Map<String, Value>> = None;

    for pat in &patterns {
        let Some(p_obj) = pat.as_object() else {
            return Err(format!(
                "AttributeError: '{}' object has no attribute 'get'",
                py_type_name(pat)
            ));
        };
        let pat_keys = match p_obj.get("keys") {
            Some(Value::Array(a)) if !a.is_empty() => a,
            _ => continue,
        };
        let pat_vec = match p_obj.get("vector") {
            Some(Value::Array(a)) if a.len() == pat_keys.len() => a,
            _ => continue,
        };

        let mut p_norm_sq = 0.0_f64;
        let mut dot = 0.0_f64;
        let mut seen: HashSet<&str> = HashSet::with_capacity(pat_keys.len());
        let mut overlap = 0usize;
        for (kv, vv) in pat_keys.iter().zip(pat_vec.iter()) {
            let Some(k) = kv.as_str() else {
                continue;
            };
            let pv =
                as_f64(vv).ok_or_else(|| "TypeError: pattern value must be numeric".to_string())?;
            p_norm_sq += pv * pv;
            if seen.insert(k)
                && let Some(qv) = q_obj.get(k).and_then(as_f64)
            {
                overlap += 1;
                dot += qv * pv;
            }
        }
        let max_len = q_obj.len().max(seen.len());
        if overlap == 0 || (overlap as f64) < 0.5 * max_len as f64 {
            continue;
        }
        let p_norm = p_norm_sq.sqrt();
        let norm = q_norm * p_norm;
        let cos_sim = if norm > 1e-10 { dot / norm } else { 0.0 };
        let sim = if q_norm >= p_norm {
            cos_sim
        } else {
            cos_sim * (q_norm / p_norm.max(1e-5))
        };
        if sim > best_sim {
            best_sim = sim;
            best_match = Some(p_obj);
        }
    }

    if best_sim >= threshold
        && let Some(m) = best_match
    {
        return Ok(Some(json!({
            "similarity": (best_sim * 10_000.0).round_ties_even() / 10_000.0,
            "matched_type": m.get("manipulation_type").cloned().unwrap_or(Value::Null),
            "matched_flags": m.get("flags").cloned().unwrap_or_else(|| json!([])),
        })));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_similar_pattern() {
        let q = json!({"m1": 0.9, "m2": 0.85});
        let pats = json!([{
            "keys": ["m1", "m2"],
            "vector": [0.9, 0.8],
            "manipulation_type": "face_swap",
            "flags": ["f1"]
        }]);
        let res = find_best_pattern(q, pats, 0.85)
            .expect("ok")
            .expect("match");
        assert_eq!(res["matched_type"], "face_swap");
        assert!(res["similarity"].as_f64().expect("sim") > 0.99);
    }

    #[test]
    fn skips_low_energy_and_cross_media() {
        let pats = json!([{
            "keys": ["facial_analysis", "gan_artifacts"],
            "vector": [0.9, 0.9],
            "manipulation_type": "face_swap",
            "flags": []
        }]);
        assert!(
            find_best_pattern(
                json!({"facial_analysis": 0.05, "gan_artifacts": 0.05}),
                pats.clone(),
                0.85
            )
            .expect("ok")
            .is_none()
        );
        assert!(
            find_best_pattern(json!({"audio_a": 0.9, "audio_b": 0.9}), pats, 0.85)
                .expect("ok")
                .is_none()
        );
    }
}
