export type PageId =
  | 'upload'
  | 'results'
  | 'batch'
  | 'feedback'
  | 'learning'
  | 'tuning'
  | 'system';

export type Theme = 'light' | 'dark';
export type GroundTruthVerdict = 'authentic' | 'deepfake';
export type ToastKind = 'success' | 'warning' | 'error';

export interface DetectionResult {
  original_filename?: string;
  media_type?: string;
  verdict?: string;
  deepfake_probability?: number;
  confidence?: number;
  manipulation_type?: string;
  module_scores?: Record<string, number>;
  flags?: string[];
  processing_time_ms?: number;
  file_hash?: string;
  error?: string;
}

export interface BatchResponse {
  results: DetectionResult[];
  total: number;
  total_time_ms: number;
  error?: string;
}

export interface FeedbackPayload {
  file_hash: string;
  media_type: string;
  original_verdict: string;
  corrected_verdict: GroundTruthVerdict;
  module_scores: Record<string, number>;
  flags: string[];
  manipulation_type: string;
}

export interface ThresholdDetail {
  authentic_samples?: number;
  deepfake_samples?: number;
  adjustment?: number;
}

export interface LearningStatus {
  feedback?: { total_records?: number };
  pattern_memory?: { stored_patterns?: number };
  classifier?: {
    is_ready?: boolean;
    accuracy?: number;
    train_samples?: number;
    min_samples_needed?: number;
  };
  adaptive_thresholds?: {
    modules_adjusted?: number;
    details?: Record<string, ThresholdDetail>;
  };
}

export interface RetrainResponse {
  status: string;
  is_ready: boolean;
  accuracy: number;
  train_samples: number;
  error?: string;
}

export interface HealthResponse {
  status?: string;
  engine?: string;
  learning?: LearningStatus;
}

export type ConfigValue = boolean | number | string | number[] | Record<string, number>;
export type ConfigGroup = Record<string, ConfigValue>;
export type DetectorConfig = Record<string, ConfigGroup | number>;

export interface ConfigResponse {
  status?: string;
  config: DetectorConfig;
  write_enabled?: boolean;
  admin_key_required?: boolean;
  error?: string;
}

export interface ApiResult<T> {
  ok: boolean;
  status: number;
  data: T;
}
