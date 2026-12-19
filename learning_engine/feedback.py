"""
Feedback Store — Persistent labeled dataset from user corrections
"""
import time
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

logger = logging.getLogger("learning_engine")


@dataclass
class FeedbackRecord:
    """One piece of user feedback on an analysis result."""
    record_id: str
    file_hash: str
    media_type: str
    original_verdict: str
    corrected_verdict: str            # user says: authentic / deepfake
    module_scores: Dict[str, float]   # feature vector at time of analysis
    flags: List[str]
    timestamp: float = 0.0
    metadata: Dict = field(default_factory=dict)


class FeedbackStore:
    """SQLAlchemy-backed store for user feedback."""

    def __init__(self):
        from learning_engine.db import SessionLocal
        self.Session = SessionLocal

    def add(self, record: FeedbackRecord, db=None):
        from learning_engine.db import FeedbackDB
        record.timestamp = record.timestamp or time.time()

        db_record = FeedbackDB(
            record_id=record.record_id,
            file_hash=record.file_hash,
            media_type=record.media_type,
            original_verdict=record.original_verdict,
            corrected_verdict=record.corrected_verdict,
            timestamp=record.timestamp,
        )
        db_record.module_scores = record.module_scores
        db_record.flags = record.flags
        db_record.metadata_dict = record.metadata

        if db is not None:
            db.add(db_record)
        else:
            with self.Session() as session:
                session.add(db_record)
                session.commit()

        logger.info("Feedback stored in DB: hash=%s  corrected=%s",
                     record.file_hash[:12], record.corrected_verdict)

    @property
    def records(self) -> List[FeedbackRecord]:
        from learning_engine.db import FeedbackDB
        with self.Session() as db:
            db_records = db.query(FeedbackDB).all()
            
        result = []
        for r in db_records:
            result.append(FeedbackRecord(
                record_id=r.record_id,
                file_hash=r.file_hash,
                media_type=r.media_type,
                original_verdict=r.original_verdict,
                corrected_verdict=r.corrected_verdict,
                module_scores=r.module_scores,
                flags=r.flags,
                timestamp=r.timestamp,
                metadata=r.metadata_dict
            ))
        return result

    def has_file_hash(self, file_hash: str, db=None) -> bool:
        from learning_engine.db import FeedbackDB
        if db is not None:
            return db.query(FeedbackDB.id).filter_by(file_hash=file_hash).first() is not None
        with self.Session() as session:
            return session.query(FeedbackDB.id).filter_by(file_hash=file_hash).first() is not None

    @property
    def count(self) -> int:
        from learning_engine.db import FeedbackDB
        with self.Session() as db:
            return db.query(FeedbackDB).count()

    def get_labeled_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (X, y) arrays for classifier training.
        y: 0=authentic, 1=deepfake."""
        X, y, _ = self.get_labeled_data_with_keys()
        return X, y

    def get_labeled_data_with_keys(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Return (X, y, feature_keys) aligned by module name across all records."""
        recs = self.records
        if not recs:
            return np.empty((0, 0)), np.empty(0), []

        valid_recs = [rec for rec in recs if rec.module_scores]
        if not valid_recs:
            return np.empty((0, 0)), np.empty(0), []

        feature_keys = sorted({k for rec in valid_recs for k in rec.module_scores.keys()})
        X_list = []
        y_list = []
        for rec in valid_recs:
            vec = np.array([rec.module_scores.get(k, 0.0) for k in feature_keys], dtype=np.float64)
            X_list.append(vec)
            y_list.append(1.0 if rec.corrected_verdict == "deepfake" else 0.0)

        X = np.array(X_list, dtype=np.float64)
        y = np.array(y_list, dtype=np.float64)
        return X, y, feature_keys
