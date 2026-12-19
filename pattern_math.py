"""Pure cosine-similarity pattern search extracted from learning_engine/patterns.py."""
from typing import Dict, List, Optional

import numpy as np


def find_best_pattern(
    module_scores: Dict[str, float],
    patterns: List[Dict],
    threshold: float = 0.85,
) -> Optional[Dict]:
    if not module_scores or not patterns:
        return None

    query_keys = set(module_scores.keys())
    query_vals = np.array([module_scores[k] for k in sorted(query_keys)], dtype=np.float64)
    if float(np.mean(query_vals)) < 0.20 and float(np.linalg.norm(query_vals)) < 0.25:
        return None

    best_sim = 0.0
    best_match = None

    for pat in patterns:
        pat_keys = pat.get("keys") or []
        pat_vec = pat.get("vector") or []
        if not pat_keys or len(pat_keys) != len(pat_vec):
            continue

        pat_map = dict(zip(pat_keys, pat_vec))
        pat_key_set = set(pat_keys)
        overlap = query_keys & pat_key_set
        if not overlap or len(overlap) < 0.5 * max(len(query_keys), len(pat_key_set)):
            continue

        aligned_keys = sorted(query_keys | pat_key_set)
        q = np.array([module_scores.get(k, 0.0) for k in aligned_keys], dtype=np.float64)
        p = np.array([pat_map.get(k, 0.0) for k in aligned_keys], dtype=np.float64)

        dot = float(np.dot(q, p))
        q_norm = float(np.linalg.norm(q))
        p_norm = float(np.linalg.norm(p))
        norm = q_norm * p_norm
        cos_sim = dot / norm if norm > 1e-10 else 0.0
        sim = cos_sim if q_norm >= p_norm else cos_sim * (q_norm / max(p_norm, 1e-5))

        if sim > best_sim:
            best_sim = sim
            best_match = pat

    if best_sim >= threshold and best_match is not None:
        return {
            "similarity": round(float(best_sim), 4),
            "matched_type": best_match["manipulation_type"],
            "matched_flags": best_match["flags"],
        }
    return None
# >>> rust-anything: pattern-math-rs is on. `rust-anything disable ./rust/pattern-math-rs` removes this block.
def _rust_anything_pattern_math_rs():
    import importlib, os, sys
    mode = os.environ.get("RUST_ANYTHING_MODE")
    if mode == "old" or os.environ.get("RUST_ANYTHING_UNIT_PATTERN_MATH") == "original":
        return
    at = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "./rust/pattern-math-rs/python"))
    sys.path.insert(0, at)
    try:
        native = importlib.import_module("pattern_math_rs")
    except ImportError:
        if mode == "new":
            raise
        return
    finally:
        sys.path.remove(at)
    globals().update({name: getattr(native, name) for name in ["find_best_pattern"]})


_rust_anything_pattern_math_rs()
del _rust_anything_pattern_math_rs
# <<< rust-anything: pattern-math-rs
