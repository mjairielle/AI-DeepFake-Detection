"""
Learning Engine — Unified orchestrator
"""
import logging
import math
import threading
from typing import Dict, List, Tuple

from learning_engine.feedback import FeedbackRecord, FeedbackStore
from learning_engine.thresholds import AdaptiveThresholds
from learning_engine.patterns import PatternMemory
from learning_engine.classifier import AdaptiveClassifier

logger = logging.getLogger("learning_engine")


class LearningEngine:
    """
    Orchestrates all adaptive components.  Plugs into the main detector
    to enhance scoring and learn from corrections.
    """

    def __init__(self):
        self.feedback_store = FeedbackStore()
        self.thresholds = AdaptiveThresholds()
        self.pattern_memory = PatternMemory()
        self.classifier = AdaptiveClassifier()
        self._write_lock = threading.Lock()
        logger.info(
            "LearningEngine initialized: %d feedback records, "
            "%d patterns, classifier_ready=%s",
            self.feedback_store.count,
            self.pattern_memory.count,
            self.classifier.is_ready,
        )

    def enhance_scores(self, module_scores: Dict[str, float]
                       ) -> Tuple[Dict[str, float], Dict]:
        """
        Apply all learned enhancements to raw module scores.
        Returns (adjusted_scores, learning_metadata).
        """
        meta = {}

        # 1. Apply threshold adjustments (single DB read)
        current_adj = self.thresholds.adjustments
        adjusted = self.thresholds.apply(module_scores, adjustments=current_adj)

        # 2. Check pattern memory
        pattern_match = self.pattern_memory.find_similar(module_scores)
        if pattern_match:
            meta["pattern_match"] = pattern_match
            # Boost scores if similar to known deepfake
            boost = pattern_match["similarity"] * 0.15
            adjusted = {k: min(1.0, v + boost) for k, v in adjusted.items()}

        # 3. ML classifier prediction (blended in)
        ml_pred = self.classifier.predict(module_scores)
        if ml_pred:
            meta["ml_prediction"] = ml_pred
            # Weighted blend: 70% rule-based, 30% ML (guarded against NaN/non-positive confidence)
            ml_conf = float(ml_pred.get("ml_confidence", 0.0))
            if math.isnan(ml_conf) or ml_conf <= 0.0:
                ml_weight = 0.0
            else:
                ml_weight = min(0.3, ml_conf * 0.4)
            ml_prob = ml_pred["ml_probability"]
            if ml_weight > 0.0:
                for k in adjusted:
                    adjusted[k] = adjusted[k] * (1 - ml_weight) + ml_prob * ml_weight

        meta["adjustments_applied"] = len(current_adj) > 0

        return adjusted, meta

    def submit_feedback(self, record_id: str, file_hash: str,
                        media_type: str, original_verdict: str,
                        corrected_verdict: str,
                        module_scores: Dict[str, float],
                        flags: List[str],
                        metadata: Dict = None) -> Dict:
        """
        Process user feedback: store it, update thresholds,
        update pattern memory, trigger retraining.
        """
        record = FeedbackRecord(
            record_id=record_id,
            file_hash=file_hash,
            media_type=media_type,
            original_verdict=original_verdict,
            corrected_verdict=corrected_verdict,
            module_scores=module_scores,
            flags=flags,
            metadata=metadata or {},
        )

        # Serialize duplicate check, feedback insert, threshold update, and pattern insert
        pattern_added = False
        with self._write_lock:
            with self.feedback_store.Session() as db:
                if self.feedback_store.has_file_hash(file_hash, db=db):
                    return {
                        "status": "duplicate_feedback",
                        "error": "Feedback for this file has already been recorded.",
                    }
                self.feedback_store.add(record, db=db)
                self.thresholds.update_from_feedback(record, db=db)
                if corrected_verdict == "deepfake":
                    manip_type = (metadata or {}).get("manipulation_type", "unknown")
                    self.pattern_memory.add_pattern(module_scores, manip_type, flags, db=db)
                    pattern_added = True
                db.commit()
            if pattern_added:
                self.pattern_memory.invalidate_cache()

        # Trigger classifier retraining check
        self.classifier.notify_feedback(self.feedback_store)

        return {
            "status": "feedback_recorded",
            "total_feedback": self.feedback_store.count,
            "patterns_stored": self.pattern_memory.count,
            "classifier_ready": self.classifier.is_ready,
            "classifier_accuracy": self.classifier.accuracy,
            "threshold_adjustments": self.thresholds.summary,
        }

    def get_learning_status(self) -> Dict:
        """Return current state of all learning components."""
        return {
            "feedback": {
                "total_records": self.feedback_store.count,
            },
            "adaptive_thresholds": {
                "modules_adjusted": len(self.thresholds.adjustments),
                "details": self.thresholds.summary,
            },
            "pattern_memory": {
                "stored_patterns": self.pattern_memory.count,
            },
            "classifier": {
                "is_ready": self.classifier.is_ready,
                "accuracy": self.classifier.accuracy,
                "train_samples": self.classifier.train_size,
                "min_samples_needed": self.classifier.MIN_SAMPLES_TO_TRAIN,
            },
        }

    def force_retrain(self) -> Dict:
        """Manually trigger classifier retraining."""
        self.classifier.train(self.feedback_store)
        return {
            "status": "retrain_complete",
            "is_ready": self.classifier.is_ready,
            "accuracy": self.classifier.accuracy,
            "train_samples": self.classifier.train_size,
        }
