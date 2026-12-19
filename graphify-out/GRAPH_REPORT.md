# Graph Report - AI-DeepFake-Detection  (2026-12-19)

## Corpus Check
- 84 files · ~46,946 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 21 file(s) not represented in the graph (top: (none) 11, .jsonl 8, .example 1)

## Summary
- 1104 nodes · 2494 edges · 48 communities (37 shown, 11 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 223 edges (avg confidence: 0.82)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `f019362b`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- security.py
- FeedbackStore
- TemporalAnalyzer
- api.py
- FacialAnalyzer
- GANArtifactAnalyzer
- LearningEngine
- FileSanitizer
- DeepfakeDetector
- gan-math-rs/src/pyconv.rs
- deepscan
- MetadataAnalyzer
- main.ts
- AI Deepfake Detection
- DataIntegrity
- RateLimiter
- AudioAnalyzer
- pyconv.rs
- test_learning_engine.py
- port.rs
- Num
- FeedbackRecord
- package.json
- compilerOptions
- PatternMemory
- FeedbackDB
- gan-math-rs
- security-core-rs/src/port.rs
- PyAny
- json
- pattern-math-rs/src/js.rs
- PyAny
- detector.py
- metadata-core-rs/src/port.rs
- Num
- Num
- DeepfakeDetector
- test_edge_cases.py
- DeepfakeDetectionConfig
- find_best_pattern
- metadata-core-rs
- pattern-math-rs
- security-core-rs

## God Nodes (most connected - your core abstractions)
1. `FacialAnalyzer` - 24 edges
2. `FeedbackStore` - 22 edges
3. `DeepfakeDetector` - 21 edges
4. `Num` - 21 edges
5. `Num` - 21 edges
6. `Num` - 21 edges
7. `Num` - 21 edges
8. `byId()` - 20 edges
9. `GANArtifactAnalyzer` - 20 edges
10. `LearningEngine` - 20 edges

## Surprising Connections (you probably didn't know these)
- `Functions` --references--> `find_best_pattern()`  [INFERRED]
  rust/pattern-math-rs/README.md → pattern_math.py
- `Functions` --references--> `analyze_jpeg_structure()`  [INFERRED]
  rust/metadata-core-rs/README.md → metadata_core.py
- `Functions` --references--> `scan_ai_signatures()`  [INFERRED]
  rust/metadata-core-rs/README.md → metadata_core.py
- `Functions` --references--> `checkerboard_score()`  [INFERRED]
  rust/gan-math-rs/README.md → gan_math.py
- `Functions` --references--> `dct_block_score()`  [INFERRED]
  rust/gan-math-rs/README.md → gan_math.py

## Import Cycles
- None detected.

## Communities (48 total, 11 thin omitted)

### Community 0 - "security.py"
Cohesion: 0.09
Nodes (4): file_sha256(), _safe_div(), _get_hmac_key(), TestHelpers

### Community 1 - "FeedbackStore"
Cohesion: 0.21
Nodes (4): FeedbackRecord, FeedbackStore, test_classifier_concurrent_train_and_predict(), test_feedback_store()

### Community 2 - "TemporalAnalyzer"
Cohesion: 0.19
Nodes (4): TemporalAnalyzer, TemporalAnalysisParams, TestTemporalAnalyzer, test_temporal_tiny_frames_and_single_frame()

### Community 3 - "api.py"
Cohesion: 0.09
Nodes (17): analyze(), analyze_batch(), _apply_detector_config(), check_rate_limit(), _coerce_scalar(), force_retrain(), handle_request_too_large(), health() (+9 more)

### Community 4 - "FacialAnalyzer"
Cohesion: 0.12
Nodes (7): FacialAnalyzer, FacialAnalysisParams, TestFacialAnalyzer, test_facial_blending_non_positive_edge_width(), test_facial_color_mismatch_excludes_face_box(), test_facial_noise_ratio_no_cutout_border_distortion(), test_facial_symmetry_width_1_no_nan()

### Community 5 - "GANArtifactAnalyzer"
Cohesion: 0.10
Nodes (12): GANArtifactAnalyzer, _gray_bytes(), checkerboard_score(), dct_block_score(), fft_and_high_freq(), noise_uniformity_score(), _to_gray(), GANArtifactParams (+4 more)

### Community 6 - "LearningEngine"
Cohesion: 0.17
Nodes (4): LearningEngine, test_classifier_imbalanced_20_samples_no_nan_and_hmac_integrity(), test_submit_feedback_atomic_rollback(), test_learning_engine()

### Community 7 - "FileSanitizer"
Cohesion: 0.06
Nodes (14): Functions, Loop, security-core-rs, check_filename_and_extension(), check_header_safety(), _sanitize_string(), validate_feedback_payload(), _validate_flags() (+6 more)

### Community 8 - "DeepfakeDetector"
Cohesion: 0.09
Nodes (6): client(), test_analyze_500_hides_internal_error(), test_analyze_mocked(), mock_analyze(), test_feedback_endpoint(), detector()

### Community 9 - "gan-math-rs/src/pyconv.rs"
Cohesion: 0.09
Nodes (31): as_number(), from_json(), is_undefined(), math_round(), number(), number_to_string(), prints_numbers_as_js_does(), rounds_as_math_round() (+23 more)

### Community 10 - "deepscan"
Cohesion: 0.10
Nodes (19): build, container_name, environment, healthcheck, image, ports, restart, volumes (+11 more)

### Community 11 - "MetadataAnalyzer"
Cohesion: 0.12
Nodes (10): MetadataAnalyzer, analyze_jpeg_structure(), scan_ai_signatures(), MetadataForensicsParams, Functions, Loop, metadata-core-rs, TestMetadataAnalyzer (+2 more)

### Community 12 - "main.ts"
Cohesion: 0.09
Nodes (64): analyzeBatch(), analyzeFile(), getConfig(), getHealth(), getLearningStatus(), postConfig(), requestJson(), retrainClassifier() (+56 more)

### Community 13 - "AI Deepfake Detection"
Cohesion: 0.17
Nodes (11): AI Deepfake Detection, API, Docker, Features, License, Limitations, Project layout, Quick start (+3 more)

### Community 14 - "DataIntegrity"
Cohesion: 0.16
Nodes (3): AdaptiveClassifier, DataIntegrity, test_adaptive_classifier()

### Community 16 - "AudioAnalyzer"
Cohesion: 0.19
Nodes (3): AudioAnalyzer, AudioAnalysisParams, TestAudioAnalyzer

### Community 17 - "pyconv.rs"
Cohesion: 0.13
Nodes (17): arg(), crate::pynum::Num, extract_bytes(), f64, float(), from_py(), FromPy, items() (+9 more)

### Community 18 - "test_learning_engine.py"
Cohesion: 0.18
Nodes (3): _set_sqlite_pragmas(), setup_test_db(), temp_dir()

### Community 19 - "port.rs"
Cohesion: 0.09
Nodes (38): as_number(), from_json(), is_undefined(), math_round(), number(), number_to_string(), prints_numbers_as_js_does(), rounds_as_math_round() (+30 more)

### Community 20 - "Num"
Cohesion: 0.07
Nodes (6): Num, Float, Int, Num, Float, Int

### Community 21 - "FeedbackRecord"
Cohesion: 0.23
Nodes (5): ThresholdStatsDB, AdaptiveThresholds, _apply_updates(), test_thresholds_inverted_feedback_does_not_push_wrong_way(), test_adaptive_thresholds()

### Community 22 - "package.json"
Cohesion: 0.16
Nodes (12): devDependencies, typescript@^5.7.3, vite@^6.0.7, name, private, scripts, build, dev (+4 more)

### Community 23 - "compilerOptions"
Cohesion: 0.14
Nodes (13): compilerOptions, isolatedModules, lib, module, moduleResolution, noEmit, noFallthroughCasesInSwitch, noUnusedLocals (+5 more)

### Community 24 - "PatternMemory"
Cohesion: 0.27
Nodes (3): PatternMemory, test_pattern_memory_cross_media_and_empty_query(), test_pattern_memory()

### Community 28 - "security-core-rs/src/port.rs"
Cohesion: 0.07
Nodes (47): as_number(), from_json(), is_undefined(), math_round(), number(), number_to_string(), prints_numbers_as_js_does(), rounds_as_math_round() (+39 more)

### Community 29 - "PyAny"
Cohesion: 0.09
Nodes (31): as_number(), from_json(), is_undefined(), math_round(), number(), number_to_string(), prints_numbers_as_js_does(), rounds_as_math_round() (+23 more)

### Community 30 - "json"
Cohesion: 0.10
Nodes (28): _dec(), _enc(), _encode_args(), _method(), call(), _wrap(), call(), _dec() (+20 more)

### Community 31 - "pattern-math-rs/src/js.rs"
Cohesion: 0.17
Nodes (10): error(), find_best_pattern(), find_best_pattern_inner(), native_module(), as_f64(), find_best_pattern(), matches_similar_pattern(), py_falsy() (+2 more)

### Community 32 - "PyAny"
Cohesion: 0.13
Nodes (17): arg(), crate::pynum::Num, extract_bytes(), f64, float(), from_py(), FromPy, items() (+9 more)

### Community 33 - "detector.py"
Cohesion: 0.15
Nodes (9): detect_media_type(), extract_audio_from_video(), ManipulationType, MediaType, Verdict, test_detect_media_type(), test_detector_analyze_image(), test_detector_analyze_video_end_to_end() (+1 more)

### Community 34 - "metadata-core-rs/src/port.rs"
Cohesion: 0.15
Nodes (13): analyze_jpeg_structure(), analyze_jpeg_structure_inner(), error(), native_module(), scan_ai_signatures(), scan_ai_signatures_inner(), analyze_jpeg_structure(), contains_bounded() (+5 more)

### Community 35 - "Num"
Cohesion: 0.15
Nodes (3): Num, Float, Int

### Community 36 - "Num"
Cohesion: 0.15
Nodes (3): Num, Float, Int

### Community 37 - "DeepfakeDetector"
Cohesion: 0.20
Nodes (7): DeepfakeDetector, DetectionResult, test_detector_no_face_skips_gan_flags(), test_detector_size_limit(), test_audio_pure_silence_not_deepfake(), test_detector_corrupt_video_and_flag_dedup_and_ai_exif(), test_detection_result()

### Community 38 - "test_edge_cases.py"
Cohesion: 0.19
Nodes (5): extract_frames(), client(), isolated_db(), test_extract_frames_downscales_large_frames(), test_extract_frames_rejects_non_positive_fps()

### Community 39 - "DeepfakeDetectionConfig"
Cohesion: 0.25
Nodes (4): DeepfakeDetectionConfig, ScoringConfig, test_config_from_json_preserves_globals_and_tuple(), test_config_serialization()

### Community 41 - "find_best_pattern"
Cohesion: 0.40
Nodes (4): find_best_pattern(), Functions, Loop, pattern-math-rs

## Knowledge Gaps
- **12 isolated node(s):** `Float`, `Int`, `Float`, `Int`, `gan-math-rs` (+7 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 290 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **11 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `FacialAnalyzer` connect `FacialAnalyzer` to `security.py`, `detector.py`, `test_edge_cases.py`, `DeepfakeDetectionConfig`, `AudioAnalyzer`?**
  _High betweenness centrality (0.039) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `FeedbackStore` (e.g. with `AdaptiveClassifier` and `LearningEngine`) actually correct?**
  _`FeedbackStore` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Float`, `Int`, `Float` to the rest of the system?**
  _12 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `security.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08637873754152824 - nodes in this community are weakly interconnected._
- **Why does `FileSanitizer` connect `FileSanitizer` to `security.py`, `test_edge_cases.py`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **Should `api.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09462365591397849 - nodes in this community are weakly interconnected._
- **Why does `Num` connect `Num` to `port.rs`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._