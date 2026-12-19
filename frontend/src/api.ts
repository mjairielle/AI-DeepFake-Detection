import type {
  ApiResult,
  BatchResponse,
  ConfigResponse,
  DetectionResult,
  FeedbackPayload,
  HealthResponse,
  LearningStatus,
  RetrainResponse,
} from './types';

const API_BASE = '';

async function requestJson<T>(path: string, init?: RequestInit): Promise<ApiResult<T>> {
  const res = await fetch(API_BASE + path, init);
  const text = await res.text();
  try {
    const data = JSON.parse(text) as T;
    return { ok: res.ok, status: res.status, data };
  } catch {
    const fallback = { error: res.statusText || `HTTP ${res.status}` } as T;
    return { ok: false, status: res.status, data: fallback };
  }
}

export function getHealth(): Promise<ApiResult<HealthResponse>> {
  return requestJson<HealthResponse>('/api/health');
}

export function getConfig(): Promise<ApiResult<ConfigResponse>> {
  return requestJson<ConfigResponse>('/api/config');
}

export function postConfig(
  body: Record<string, unknown>,
  adminKey?: string,
): Promise<ApiResult<ConfigResponse>> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (adminKey) headers['X-Admin-Key'] = adminKey;
  return requestJson<ConfigResponse>('/api/config', {
    method: 'POST',
    headers,
    body: JSON.stringify(body),
  });
}

export function analyzeFile(file: File): Promise<ApiResult<DetectionResult>> {
  const formData = new FormData();
  formData.append('file', file);
  return requestJson<DetectionResult>('/api/analyze', { method: 'POST', body: formData });
}

export function analyzeBatch(files: File[]): Promise<ApiResult<BatchResponse>> {
  const formData = new FormData();
  files.forEach((f) => formData.append('files', f));
  return requestJson<BatchResponse>('/api/analyze/batch', { method: 'POST', body: formData });
}

export function submitFeedback(
  payload: FeedbackPayload,
): Promise<ApiResult<{ status?: string; error?: string }>> {
  return requestJson<{ status?: string; error?: string }>('/api/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function getLearningStatus(): Promise<ApiResult<LearningStatus>> {
  return requestJson<LearningStatus>('/api/learning/status');
}

export function retrainClassifier(adminKey?: string): Promise<ApiResult<RetrainResponse>> {
  const headers: Record<string, string> = {};
  if (adminKey) headers['X-Admin-Key'] = adminKey;
  return requestJson<RetrainResponse>('/api/learning/retrain', { method: 'POST', headers });
}
