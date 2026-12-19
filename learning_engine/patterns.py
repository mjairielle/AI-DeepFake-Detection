"""
Pattern Memory — Fingerprint database of known deepfakes
"""
import time
import logging
import threading
from typing import Dict, List, Optional

import pattern_math

logger = logging.getLogger("learning_engine")


class PatternMemory:
    """
    Stores feature-vector fingerprints of confirmed deepfakes in DB.
    """

    def __init__(self):
        from learning_engine.db import SessionLocal
        self.Session = SessionLocal
        self._cache: Optional[List[Dict]] = None
        self._cache_lock = threading.Lock()

    def invalidate_cache(self):
        with self._cache_lock:
            self._cache = None

    @property
    def patterns(self) -> List[Dict]:
        from learning_engine.db import PatternDB
        with self._cache_lock:
            if self._cache is not None:
                return list(self._cache)
            with self.Session() as db:
                db_patterns = db.query(PatternDB).order_by(PatternDB.id.desc()).limit(1000).all()

            result = []
            for p in db_patterns:
                result.append({
                    "vector": p.vector,
                    "keys": p.keys,
                    "manipulation_type": p.manipulation_type,
                    "flags": p.flags,
                    "timestamp": p.timestamp
                })
            self._cache = result
            return list(result)

    def add_pattern(self, module_scores: Dict[str, float],
                    manipulation_type: str, flags: List[str], db=None):
        """Store a confirmed deepfake's feature vector."""
        if not module_scores:
            return
        from learning_engine.db import PatternDB
        keys = sorted(module_scores.keys())
        vector = [module_scores[k] for k in keys]

        db_pattern = PatternDB(
            manipulation_type=manipulation_type,
            timestamp=time.time()
        )
        db_pattern.vector = vector
        db_pattern.keys = keys
        db_pattern.flags = flags[:10]

        if db is not None:
            db.add(db_pattern)
        else:
            with self.Session() as session:
                session.add(db_pattern)
                session.commit()
            self.invalidate_cache()

        logger.info("Pattern stored: type=%s", manipulation_type)

    def find_similar(self, module_scores: Dict[str, float],
                     threshold: float = 0.85) -> Optional[Dict]:
        """Check if current scores are similar to any known deepfake pattern.
        Returns the best match or None."""
        if not module_scores:
            return None
        current_patterns = self.patterns
        if not current_patterns:
            return None
        return pattern_math.find_best_pattern(module_scores, current_patterns, threshold)

    @property
    def count(self) -> int:
        from learning_engine.db import PatternDB
        with self.Session() as db:
            return db.query(PatternDB).count()
