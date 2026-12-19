import {
  analyzeBatch,
  analyzeFile,
  getConfig,
  getHealth,
  getLearningStatus,
  postConfig,
  retrainClassifier,
  submitFeedback,
} from './api';
import type {
  BatchResponse,
  ConfigGroup,
  DetectionResult,
  DetectorConfig,
  GroundTruthVerdict,
  PageId,
  Theme,
  ToastKind,
} from './types';

const THEME_KEY = 'deepscan-theme';
const VALID_PAGES = new Set<PageId>([
  'upload',
  'results',
  'batch',
  'feedback',
  'learning',
  'tuning',
  'system',
]);

const TUNING_SECTIONS: Record<string, { title: string }> = {
  scoring: { title: 'Scoring and thresholds' },
  facial: { title: 'Facial analysis' },
  temporal: { title: 'Temporal and video analysis' },
  audio: { title: 'Audio analysis' },
  gan: { title: 'GAN and AI artifact detection' },
  metadata: { title: 'Metadata and provenance' },
};

let lastResult: DetectionResult | null = null;
let selectedVerdict: GroundTruthVerdict | null = null;
let selectedFile: File | null = null;
let selectedBatchFiles: File[] = [];
let copyHashResetTimer: number | null = null;

const COPY_ICON_SVG =
  '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" aria-hidden="true"><rect x="9" y="9" width="13" height="13"></rect><path d="M5 15H4V4h11v1"></path></svg>';
const CHECK_ICON_SVG =
  '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.25" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"></polyline></svg>';

function byId<T extends HTMLElement = HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing required element: #${id}`);
  }
  return el as T;
}

function escapeHtml(value: unknown): string {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function toSentenceCase(raw: unknown): string {
  const clean = String(raw ?? '').replace(/_/g, ' ').trim();
  if (!clean) return '';
  return clean.charAt(0).toUpperCase() + clean.slice(1).toLowerCase();
}

function preventDefaults(e: Event): void {
  e.preventDefault();
  e.stopPropagation();
}

// ── Loading & Toast ──────────────────────────────────────────────────────────

function showLoading(msg = 'Running forensic analysis...'): void {
  byId('loading-text').textContent = msg;
  byId('loading-overlay').classList.add('active');
}

function hideLoading(): void {
  byId('loading-overlay').classList.remove('active');
}

function showToast(message: string, type: ToastKind = 'success'): void {
  const container = byId('toast-container');
  const toast = document.createElement('div');
  toast.className = 'toast';
  toast.setAttribute('data-type', type);

  const prefix = document.createElement('span');
  prefix.textContent = type === 'error' ? '[ERR]' : type === 'warning' ? '[WARN]' : '[OK]';

  const text = document.createElement('span');
  text.textContent = message;

  toast.appendChild(prefix);
  toast.appendChild(text);
  container.appendChild(toast);
  window.setTimeout(() => toast.remove(), 3200);
}

// ── Theme ────────────────────────────────────────────────────────────────────

function syncThemeButtons(theme: Theme): void {
  const lightBtn = document.getElementById('theme-light-btn');
  const darkBtn = document.getElementById('theme-dark-btn');
  if (!lightBtn || !darkBtn) return;
  const isDark = theme === 'dark';
  lightBtn.classList.toggle('active', !isDark);
  lightBtn.setAttribute('aria-pressed', String(!isDark));
  darkBtn.classList.toggle('active', isDark);
  darkBtn.setAttribute('aria-pressed', String(isDark));
}

function setTheme(theme: Theme, persist = true): void {
  const next: Theme = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', next);
  document.documentElement.classList.toggle('dark', next === 'dark');
  document
    .getElementById('meta-theme-color')
    ?.setAttribute('content', next === 'dark' ? '#111722' : '#FBFBF9');
  if (persist) {
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch {
      // Storage may be blocked in restricted browser contexts.
    }
  }
  syncThemeButtons(next);
}

function initThemeControls(): void {
  const attr = document.documentElement.getAttribute('data-theme');
  const current: Theme = attr === 'dark' ? 'dark' : 'light';
  syncThemeButtons(current);

  document.getElementById('theme-light-btn')?.addEventListener('click', () => setTheme('light'));
  document.getElementById('theme-dark-btn')?.addEventListener('click', () => setTheme('dark'));

  if (window.matchMedia) {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    mq.addEventListener?.('change', (e) => {
      let stored: string | null = null;
      try {
        stored = localStorage.getItem(THEME_KEY);
      } catch {
        // Ignore storage errors.
      }
      if (stored !== 'light' && stored !== 'dark') {
        setTheme(e.matches ? 'dark' : 'light', false);
      }
    });
  }
}

// ── Navigation ───────────────────────────────────────────────────────────────

function clearFeedbackValidation(): void {
  document.getElementById('feedback-error-box')?.classList.add('hidden');
  document.getElementById('fb-hash')?.removeAttribute('aria-invalid');
  document.getElementById('verdict-toggle-group')?.removeAttribute('aria-invalid');
}

function navigateTo(page: string, updateHash = true): void {
  const targetPage: PageId = VALID_PAGES.has(page as PageId) ? (page as PageId) : 'upload';
  clearFeedbackValidation();

  document.querySelectorAll('.page-section').forEach((s) => s.classList.remove('active'));
  document.getElementById('page-' + targetPage)?.classList.add('active');

  document.querySelectorAll('.nav-link, .nav-link-mobile').forEach((l) => {
    const isActive = l.getAttribute('data-page') === targetPage;
    l.classList.toggle('active', isActive);
    if (isActive) {
      l.setAttribute('aria-current', 'page');
    } else {
      l.removeAttribute('aria-current');
    }
  });

  byId('mobile-nav-drawer').classList.add('hidden');
  document.getElementById('mobile-menu-btn')?.setAttribute('aria-expanded', 'false');

  if (updateHash && window.location.hash !== '#' + targetPage) {
    history.pushState(null, '', '#' + targetPage);
  }

  if (targetPage === 'learning') void fetchLearningStatus();
  if (targetPage === 'tuning') void fetchConfig();
  if (targetPage === 'system') void fetchHealth();

  window.scrollTo({ top: 0, behavior: 'auto' });
}

function toggleMobileMenu(): void {
  const drawer = byId('mobile-nav-drawer');
  const isHidden = drawer.classList.toggle('hidden');
  document.getElementById('mobile-menu-btn')?.setAttribute('aria-expanded', String(!isHidden));
}

// ── Single File Analyze ──────────────────────────────────────────────────────

function clearSelectedFile(): void {
  selectedFile = null;
  byId<HTMLInputElement>('file-input').value = '';
  byId('file-manifest-card').classList.add('hidden');
  byId('upload-progress-box').classList.add('hidden');
}

function handleFileChosen(file: File): void {
  selectedFile = file;
  byId('file-manifest-card').classList.remove('hidden');
  byId('manifest-name').textContent = file.name;
  byId('manifest-meta').textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB - Ready for analysis`;

  const iconEl = byId('manifest-icon');
  if (file.type.startsWith('video/')) {
    iconEl.innerHTML =
      '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75"><rect x="2" y="5" width="15" height="14"></rect><polygon points="17 9 22 6 22 18 17 15"></polygon></svg>';
  } else if (file.type.startsWith('audio/')) {
    iconEl.innerHTML =
      '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75"><line x1="6" y1="8" x2="6" y2="16"></line><line x1="10" y1="5" x2="10" y2="19"></line><line x1="14" y1="8" x2="14" y2="16"></line><line x1="18" y1="10" x2="18" y2="14"></line></svg>';
  } else {
    iconEl.innerHTML =
      '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75"><rect x="3" y="3" width="18" height="18"></rect><circle cx="8.5" cy="8.5" r="1.5"></circle><polyline points="21 15 16 10 5 21"></polyline></svg>';
  }
  byId('analyze-error-box').classList.add('hidden');
}

async function runSingleAnalyze(): Promise<void> {
  if (!selectedFile) {
    showToast('Please select a file to analyze.', 'warning');
    return;
  }

  const errorBox = byId('analyze-error-box');
  errorBox.classList.add('hidden');

  const analyzeBtn = byId<HTMLButtonElement>('analyze-btn');
  const progressBox = byId('upload-progress-box');
  const progressBar = byId('upload-progress-bar');
  const progressPct = byId('upload-progress-pct');

  analyzeBtn.disabled = true;
  progressBox.classList.remove('hidden');
  progressBar.classList.add('is-indeterminate');
  progressPct.textContent = 'Analyzing...';

  try {
    const res = await analyzeFile(selectedFile);

    if (res.ok) {
      progressBar.classList.remove('is-indeterminate');
      progressPct.textContent = 'Complete';
      lastResult = res.data;
      renderResults(res.data);
      progressBox.classList.add('hidden');
      navigateTo('results');
    } else {
      progressBar.classList.remove('is-indeterminate');
      progressBox.classList.add('hidden');
      errorBox.classList.remove('hidden');
      const msg = res.data.error || 'Analysis failed.';
      byId('analyze-error-msg').textContent = msg;
      showToast('Error: ' + msg, 'error');
    }
  } catch {
    progressBar.classList.remove('is-indeterminate');
    progressBox.classList.add('hidden');
    errorBox.classList.remove('hidden');
    byId('analyze-error-msg').textContent =
      'Server connection failed. Verify the backend daemon is running.';
    showToast('Connection failed. Backend offline.', 'error');
  } finally {
    analyzeBtn.disabled = false;
  }
}

// ── Results Rendering ────────────────────────────────────────────────────────

function renderResults(data: DetectionResult): void {
  lastResult = data;

  byId('results-empty-state').classList.add('hidden');
  byId('results-content').classList.remove('hidden');

  const filenameEl = byId('result-filename');
  filenameEl.textContent = data.original_filename || 'evidence_sample';
  filenameEl.classList.remove('hidden');

  const prob = Number(data.deepfake_probability || 0);
  byId('result-prob-pct').textContent = `${Math.round(prob * 100)}%`;

  const circumference = 414.69;
  const circleEl = byId('gauge-circle');
  circleEl.style.strokeDashoffset = String(circumference * (1 - Math.max(0, Math.min(1, prob))));

  const v = (data.verdict || 'inconclusive').toLowerCase();
  const badge = byId('result-verdict-badge');
  const headline = byId('result-headline');
  const subheadline = byId('result-subheadline');
  const explanation = byId('result-verdict-explanation');

  badge.className = 'verdict-tag ' + v;
  badge.textContent = v.toUpperCase();

  circleEl.classList.remove('gauge-deepfake', 'gauge-suspicious', 'gauge-authentic');
  if (v === 'deepfake') {
    circleEl.classList.add('gauge-deepfake');
    headline.textContent = 'Likely deepfake';
    subheadline.textContent =
      'Forensic inference detected multi-modal manipulation across acoustic and spatial features.';
    explanation.textContent =
      'Exceeds critical threshold for automated classification. Manual verification suggested.';
  } else if (v === 'authentic') {
    circleEl.classList.add('gauge-authentic');
    headline.textContent = 'Authentic media verified';
    subheadline.textContent =
      'No systemic synthetic artifacts or localized splicing signatures detected.';
    explanation.textContent = 'Within standard camera and acoustic tolerance thresholds.';
  } else {
    circleEl.classList.add('gauge-suspicious');
    headline.textContent = 'Suspicious patterns detected';
    subheadline.textContent =
      'Anomalous compression or frequency characteristics warrant secondary human review.';
    explanation.textContent = 'Elevated anomaly score requiring manual verification.';
  }

  byId('result-confidence-val').textContent = `${Math.round((data.confidence || 0) * 100)}%`;
  byId('result-manip-type').textContent = data.manipulation_type || 'unknown';
  byId('result-file-hash').textContent = data.file_hash || 'None';
  byId('result-latency').textContent = `${(data.processing_time_ms || 0).toLocaleString()} ms`;

  const flagsContainer = byId('result-flags-container');
  flagsContainer.innerHTML = '';
  const flagsList = data.flags || [];
  if (flagsList.length === 0) {
    flagsContainer.innerHTML =
      '<p class="section-subtext">No manipulation flags raised during ingestion.</p>';
  } else {
    flagsList.forEach((f) => {
      const row = document.createElement('div');
      row.className = 'flag-row';
      row.innerHTML = `
        <svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" aria-hidden="true">
          <path d="M10.29 3.86L1.82 18h18.36z"></path>
          <line x1="12" y1="9" x2="12" y2="13"></line>
          <line x1="12" y1="17" x2="12.01" y2="17"></line>
        </svg>
        <span>${escapeHtml(String(f).replace(/_/g, ' '))}</span>
      `;
      flagsContainer.appendChild(row);
    });
  }

  const scoresContainer = byId('result-scores-container');
  scoresContainer.innerHTML = '';
  const scores = data.module_scores || {};
  const entries = Object.entries(scores);
  byId('result-model-count').textContent = `${entries.length} decoders`;

  if (entries.length === 0) {
    scoresContainer.innerHTML =
      '<p class="section-subtext">No module scores recorded for this file.</p>';
  } else {
    entries.forEach(([modName, scoreVal]) => {
      const scorePct = Math.round(scoreVal * 100);
      const fillClass =
        scoreVal >= 0.7 ? 'score-fill-high' : scoreVal >= 0.35 ? 'score-fill-med' : 'score-fill-low';
      const item = document.createElement('div');
      item.className = 'score-row';
      item.innerHTML = `
        <div class="score-row-head">
          <span>${escapeHtml(toSentenceCase(modName))}</span>
          <span class="mono tabular">${scorePct}%</span>
        </div>
        <div class="score-bar-track">
          <div class="score-bar-fill ${fillClass}" style="width: ${scorePct}%;"></div>
        </div>
      `;
      scoresContainer.appendChild(item);
    });
  }

  byId<HTMLInputElement>('fb-hash').value = data.file_hash || '';
  byId<HTMLInputElement>('fb-original-verdict').value = (data.verdict || '').toUpperCase();
  byId<HTMLSelectElement>('fb-media-type').value = data.media_type || 'image';
  byId<HTMLSelectElement>('fb-manipulation-type').value = data.manipulation_type || 'unknown';
  byId('feedback-empty-notice').classList.toggle('hidden', Boolean(data.file_hash));
  clearFeedbackValidation();
}

function copyResultHash(): void {
  const hash = byId('result-file-hash').textContent || '';
  if (!hash || hash === 'None') {
    showToast('No digest available to copy.', 'warning');
    return;
  }
  const copyBtn = document.getElementById('copy-hash-btn');
  void navigator.clipboard.writeText(hash).then(() => {
    showToast('SHA-256 hash copied to clipboard.');
    if (!copyBtn) return;
    if (copyHashResetTimer !== null) {
      window.clearTimeout(copyHashResetTimer);
    }
    copyBtn.innerHTML = CHECK_ICON_SVG;
    copyBtn.setAttribute('aria-label', 'SHA-256 digest copied');
    copyHashResetTimer = window.setTimeout(() => {
      copyBtn.innerHTML = COPY_ICON_SVG;
      copyBtn.setAttribute('aria-label', 'Copy SHA-256 digest');
      copyHashResetTimer = null;
    }, 1600);
  });
}

// ── Batch Analysis ───────────────────────────────────────────────────────────

function handleBatchFiles(files: File[]): void {
  selectedBatchFiles = selectedBatchFiles.concat(files);
  updateBatchUI();
}

function clearBatchQueue(): void {
  selectedBatchFiles = [];
  byId<HTMLInputElement>('batch-file-input').value = '';
  updateBatchUI();
  byId('batch-results-panel').classList.add('hidden');
}

function updateBatchUI(): void {
  const count = selectedBatchFiles.length;
  byId('batch-queue-count').textContent = `${count} files queued`;
  const totalBytes = selectedBatchFiles.reduce((acc, f) => acc + f.size, 0);
  byId('batch-queue-size').textContent = `${(totalBytes / (1024 * 1024)).toFixed(1)} MB total`;

  byId<HTMLButtonElement>('batch-clear-btn').disabled = count === 0;

  const chipsContainer = byId('batch-chips-container');
  chipsContainer.innerHTML = '';
  selectedBatchFiles.slice(0, 8).forEach((f, idx) => {
    const chip = document.createElement('div');
    chip.className = 'batch-file-item';

    const nameSpan = document.createElement('span');
    nameSpan.className = 'mono batch-file-name';
    nameSpan.textContent = f.name;

    const removeBtn = document.createElement('button');
    removeBtn.className = 'icon-btn';
    removeBtn.type = 'button';
    removeBtn.setAttribute('aria-label', `Remove ${f.name}`);
    removeBtn.innerHTML =
      '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>';
    removeBtn.addEventListener('click', () => {
      selectedBatchFiles.splice(idx, 1);
      updateBatchUI();
    });

    chip.appendChild(nameSpan);
    chip.appendChild(removeBtn);
    chipsContainer.appendChild(chip);
  });

  if (count > 8) {
    const more = document.createElement('div');
    more.className = 'batch-file-item text-muted-mono';
    more.textContent = `+${count - 8} more files queued`;
    chipsContainer.appendChild(more);
  }
}

function renderBatchResults(data: BatchResponse): void {
  byId('batch-results-panel').classList.remove('hidden');
  const tbody = byId('batch-results-body');
  tbody.innerHTML = '';

  let deepfakeCount = 0;
  let authenticCount = 0;
  let suspiciousCount = 0;
  let errorCount = 0;

  (data.results || []).forEach((r, idx) => {
    const isError = Boolean(r.error) || (r.verdict || '').toLowerCase() === 'error';
    let verdictCellHtml: string;
    if (isError) {
      errorCount++;
      const errText = r.error || 'Analysis failed';
      verdictCellHtml = `<span class="verdict-tag error" title="${escapeHtml(errText)}">error</span> <span class="text-muted-mono">${escapeHtml(errText)}</span>`;
    } else {
      const v = (r.verdict || 'inconclusive').toLowerCase();
      if (v === 'deepfake') deepfakeCount++;
      else if (v === 'authentic') authenticCount++;
      else suspiciousCount++;
      verdictCellHtml = `<span class="verdict-tag ${escapeHtml(v)}">${escapeHtml(v)}</span>`;
    }

    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${idx + 1}</td>
      <td>${escapeHtml(r.original_filename || '-')}</td>
      <td>${escapeHtml((r.media_type || '-').toUpperCase())}</td>
      <td>${verdictCellHtml}</td>
      <td class="num-col">${r.deepfake_probability !== undefined ? (r.deepfake_probability * 100).toFixed(1) + '%' : '-'}</td>
      <td class="num-col">${r.confidence !== undefined ? (r.confidence * 100).toFixed(1) + '%' : '-'}</td>
      <td class="num-col">${r.processing_time_ms !== undefined ? Math.round(r.processing_time_ms) + ' ms' : '-'}</td>
    `;
    tbody.appendChild(tr);
  });

  byId('batch-summary-badge').textContent =
    `${data.total} analyzed in ${data.total_time_ms || 0} ms`;
  byId('batch-summary-metrics').innerHTML = `
    <span>Total: <strong>${data.total}</strong></span>
    <span>Deepfakes: <strong>${deepfakeCount}</strong></span>
    <span>Suspicious: <strong>${suspiciousCount}</strong></span>
    <span>Authentic: <strong>${authenticCount}</strong></span>
    ${errorCount > 0 ? `<span>Errors: <strong>${errorCount}</strong></span>` : ''}
  `;
  showToast('Batch analysis completed successfully.');
}

async function runBatchAnalyze(): Promise<void> {
  if (selectedBatchFiles.length === 0) {
    showToast('Please select files for the batch queue.', 'warning');
    return;
  }
  showLoading(`Batch inference on ${selectedBatchFiles.length} files...`);
  try {
    const res = await analyzeBatch(selectedBatchFiles);
    if (res.ok) {
      renderBatchResults(res.data);
    } else {
      showToast('Batch error: ' + (res.data.error || 'Failed'), 'error');
    }
  } catch {
    showToast('Connection failed.', 'error');
  } finally {
    hideLoading();
  }
}

// ── Feedback ─────────────────────────────────────────────────────────────────

function selectVerdict(v: GroundTruthVerdict): void {
  selectedVerdict = v;
  const authBtn = byId('toggle-authentic');
  const fakeBtn = byId('toggle-deepfake');

  authBtn.classList.toggle('active', v === 'authentic');
  authBtn.setAttribute('aria-pressed', String(v === 'authentic'));
  fakeBtn.classList.toggle('active', v === 'deepfake');
  fakeBtn.setAttribute('aria-pressed', String(v === 'deepfake'));

  byId('verdict-toggle-group').removeAttribute('aria-invalid');
  if (byId<HTMLInputElement>('fb-hash').value) {
    byId('feedback-error-box').classList.add('hidden');
  }
}

function showFeedbackError(msg: string, invalidId?: string): void {
  byId('feedback-error-msg').textContent = msg;
  byId('feedback-error-box').classList.remove('hidden');
  if (invalidId) {
    document.getElementById(invalidId)?.setAttribute('aria-invalid', 'true');
  }
}

async function handleFeedbackSubmit(e: SubmitEvent): Promise<void> {
  e.preventDefault();
  clearFeedbackValidation();

  const hash = byId<HTMLInputElement>('fb-hash').value.trim();
  if (!hash) {
    showFeedbackError(
      'Analyze a file first so a SHA-256 hash and original verdict are populated.',
      'fb-hash',
    );
    return;
  }
  if (!selectedVerdict) {
    showFeedbackError('Select a ground truth verdict before submitting feedback.', 'verdict-toggle-group');
    return;
  }

  showLoading('Submitting calibration record...');
  try {
    const res = await submitFeedback({
      file_hash: hash,
      media_type: byId<HTMLSelectElement>('fb-media-type').value,
      original_verdict: byId<HTMLInputElement>('fb-original-verdict').value.toLowerCase(),
      corrected_verdict: selectedVerdict,
      module_scores: lastResult?.module_scores || {},
      flags: lastResult?.flags || [],
      manipulation_type: byId<HTMLSelectElement>('fb-manipulation-type').value,
    });
    if (res.ok) {
      showToast('Calibration record registered successfully.');
      navigateTo('learning');
    } else {
      const msg = res.data.error || 'Submission failed.';
      showFeedbackError(msg);
      showToast('Error: ' + msg, 'error');
    }
  } catch {
    showFeedbackError('Connection failed. Verify the backend daemon is running.');
    showToast('Connection failed.', 'error');
  } finally {
    hideLoading();
  }
}

// ── Adaptive Learning ────────────────────────────────────────────────────────

async function fetchLearningStatus(): Promise<void> {
  try {
    const res = await getLearningStatus();
    const data = res.data;
    byId('lr-feedback').textContent = String(data.feedback?.total_records ?? 0);
    byId('lr-patterns').textContent = String(data.pattern_memory?.stored_patterns ?? 0);

    const ready = Boolean(data.classifier?.is_ready);
    byId('lr-ready').textContent = ready ? 'Yes' : 'No';
    byId('lr-ready-dot').classList.toggle('ready', ready);
    byId('lr-accuracy').textContent = ready
      ? `(${((data.classifier?.accuracy ?? 0) * 100).toFixed(1)}%)`
      : '';
    byId('lr-adjusted').textContent = String(data.adaptive_thresholds?.modules_adjusted ?? 0);

    const tbody = byId('threshold-table-body');
    tbody.innerHTML = '';
    const entries = Object.entries(data.adaptive_thresholds?.details || {});
    if (entries.length === 0) {
      tbody.innerHTML =
        '<tr><td colspan="4" class="text-muted-mono">No adaptive threshold adjustments recorded yet.</td></tr>';
      return;
    }
    entries.forEach(([mod, info]) => {
      const tr = document.createElement('tr');
      const adj =
        info.adjustment !== undefined
          ? (info.adjustment >= 0 ? '+' : '') + info.adjustment.toFixed(4)
          : '-';
      tr.innerHTML = `
        <td>${escapeHtml(mod)}</td>
        <td class="num-col">${info.authentic_samples || 0}</td>
        <td class="num-col">${info.deepfake_samples || 0}</td>
        <td class="num-col">${escapeHtml(adj)}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.warn('Could not fetch learning status:', err);
  }
}

function getAdminKey(): string {
  return (document.getElementById('tuning-admin-key') as HTMLInputElement | null)?.value.trim() || '';
}

async function handleRetrain(): Promise<void> {
  showLoading('Retraining classifier...');
  try {
    const res = await retrainClassifier(getAdminKey());
    if (res.ok) {
      showToast(`Retraining complete. Accuracy: ${((res.data.accuracy || 0) * 100).toFixed(1)}%`);
      void fetchLearningStatus();
    } else {
      showToast('Retrain error: ' + (res.data.error || 'Failed'), 'error');
    }
  } catch {
    showToast('Connection failed.', 'error');
  } finally {
    hideLoading();
  }
}

// ── Tuning ───────────────────────────────────────────────────────────────────

async function fetchConfig(): Promise<void> {
  try {
    const res = await getConfig();
    if (!res.ok) {
      showToast('Error: ' + (res.data.error || 'Failed to load configuration.'), 'error');
      return;
    }
    const adminKeyRequired = Boolean(res.data.admin_key_required);
    const readOnly = res.data.write_enabled === false && !adminKeyRequired;
    document.getElementById('tuning-admin-key-box')?.classList.toggle('hidden', !adminKeyRequired);
    document.getElementById('tuning-auth-notice')?.classList.toggle('hidden', !readOnly);
    const saveBtn = document.getElementById('save-config-btn') as HTMLButtonElement | null;
    const resetBtn = document.getElementById('reset-config-btn') as HTMLButtonElement | null;
    if (saveBtn) saveBtn.disabled = readOnly;
    if (resetBtn) resetBtn.disabled = readOnly;
    renderAllTuningPanels(res.data.config);
  } catch {
    showToast('Failed to load configuration.', 'error');
  }
}

function createParamCard(
  group: string,
  key: string,
  val: unknown,
  subkey: string | null = null,
): HTMLDivElement {
  const card = document.createElement('div');
  card.className = 'param-card';
  const label = subkey
    ? `${toSentenceCase(subkey)} / ${key.replace(/_/g, ' ').toLowerCase()}`
    : toSentenceCase(key);
  const subkeyAttr = subkey ? `data-subkey="${escapeHtml(subkey)}"` : '';
  const safeGroup = escapeHtml(group);
  const safeKey = escapeHtml(key);

  if (typeof val === 'boolean') {
    card.innerHTML = `
      <div class="param-card-header"><span class="param-name">${escapeHtml(label)}</span></div>
      <div class="param-toggle">
        <label class="toggle-switch">
          <input type="checkbox" class="tuning-input" data-group="${safeGroup}" ${subkeyAttr} data-key="${safeKey}" ${val ? 'checked' : ''}>
          <span class="toggle-track"></span>
        </label>
        <span class="toggle-label text-muted-mono">${val ? 'Enabled' : 'Disabled'}</span>
      </div>
    `;
    const cb = card.querySelector<HTMLInputElement>('input[type="checkbox"]');
    const toggleLabel = card.querySelector('.toggle-label');
    cb?.addEventListener('change', () => {
      if (toggleLabel) toggleLabel.textContent = cb.checked ? 'Enabled' : 'Disabled';
    });
  } else if (typeof val === 'number' && val >= 0 && val <= 1 && !Number.isInteger(val)) {
    card.innerHTML = `
      <div class="param-card-header">
        <span class="param-name">${escapeHtml(label)}</span>
        <span class="param-value-display">${val.toFixed(2)}</span>
      </div>
      <input type="range" class="tuning-input" data-group="${safeGroup}" ${subkeyAttr} data-key="${safeKey}" min="0" max="1" step="0.01" value="${val}">
      <div class="param-range-bounds"><span>0.00</span><span>1.00</span></div>
    `;
    const slider = card.querySelector<HTMLInputElement>('input[type="range"]');
    const display = card.querySelector('.param-value-display');
    slider?.addEventListener('input', () => {
      if (display) display.textContent = parseFloat(slider.value).toFixed(2);
    });
  } else if (typeof val === 'number') {
    card.innerHTML = `
      <div class="param-card-header">
        <span class="param-name">${escapeHtml(label)}</span>
        <span class="param-value-display">${escapeHtml(val)}</span>
      </div>
      <input type="number" class="tuning-input" data-group="${safeGroup}" ${subkeyAttr} data-key="${safeKey}" value="${escapeHtml(val)}" step="any">
    `;
    const numInput = card.querySelector<HTMLInputElement>('input[type="number"]');
    const display = card.querySelector('.param-value-display');
    numInput?.addEventListener('input', () => {
      if (display) display.textContent = numInput.value;
    });
  } else {
    card.innerHTML = `
      <div class="param-card-header"><span class="param-name">${escapeHtml(label)}</span></div>
      <input type="text" class="tuning-input" data-group="${safeGroup}" ${subkeyAttr} data-key="${safeKey}" value="${escapeHtml(val)}">
    `;
  }
  return card;
}

function renderAllTuningPanels(config: DetectorConfig): void {
  const container = byId('tuning-panels-container');
  container.innerHTML = '';

  Object.entries(TUNING_SECTIONS).forEach(([groupKey, meta]) => {
    const rawGroup = config[groupKey];
    if (!rawGroup || typeof rawGroup !== 'object') return;
    const groupData = rawGroup as ConfigGroup;

    const items: Array<{ subkey: string | null; key: string; val: unknown }> = [];
    Object.entries(groupData).forEach(([k, v]) => {
      if (Array.isArray(v)) return;
      if (typeof v === 'object' && v !== null) {
        Object.entries(v).forEach(([subK, subV]) => {
          items.push({ subkey: k, key: subK, val: subV });
        });
      } else {
        items.push({ subkey: null, key: k, val: v });
      }
    });

    const section = document.createElement('div');
    section.className = 'tuning-section' + (groupKey === 'scoring' ? ' open' : '');
    section.innerHTML = `
      <button class="tuning-section-header" type="button" aria-expanded="${groupKey === 'scoring' ? 'true' : 'false'}">
        <span class="tuning-section-title">
          <h3>${escapeHtml(meta.title)}</h3>
          <span class="param-count-text">${items.length} parameters</span>
        </span>
        <svg class="icon tuning-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" aria-hidden="true">
          <polyline points="6 9 12 15 18 9"></polyline>
        </svg>
      </button>
      <div class="tuning-section-body">
        <div class="tuning-grid" id="tuning-grid-${escapeHtml(groupKey)}"></div>
      </div>
    `;

    const headerBtn = section.querySelector<HTMLButtonElement>('.tuning-section-header');
    headerBtn?.addEventListener('click', () => {
      const isOpen = section.classList.toggle('open');
      headerBtn.setAttribute('aria-expanded', String(isOpen));
    });

    container.appendChild(section);
    const grid = section.querySelector('.tuning-grid');
    items.forEach((item) => {
      grid?.appendChild(createParamCard(groupKey, item.key, item.val, item.subkey));
    });
  });
}

async function saveConfig(): Promise<void> {
  const newConfig: Record<string, Record<string, unknown>> = {};
  document.querySelectorAll<HTMLInputElement>('.tuning-input').forEach((input) => {
    const group = input.dataset.group;
    const subkey = input.dataset.subkey;
    const key = input.dataset.key;
    if (!group || !key) return;
    if (!newConfig[group]) newConfig[group] = {};

    let val: unknown;
    if (input.type === 'checkbox') {
      val = input.checked;
    } else if (input.type === 'range' || input.type === 'number') {
      val = parseFloat(input.value);
    } else {
      const raw = input.value;
      val = !Number.isNaN(parseFloat(raw)) && Number.isFinite(Number(raw)) ? parseFloat(raw) : raw;
    }

    if (subkey) {
      const existing = (newConfig[group][subkey] as Record<string, unknown> | undefined) ?? {};
      existing[key] = val;
      newConfig[group][subkey] = existing;
    } else {
      newConfig[group][key] = val;
    }
  });

  showLoading('Saving configuration...');
  try {
    const res = await postConfig(newConfig, getAdminKey());
    if (res.ok) {
      showToast('Engine configuration updated successfully.');
    } else {
      showToast('Error: ' + (res.data.error || 'Save failed'), 'error');
    }
  } catch {
    showToast('Failed to save configuration.', 'error');
  } finally {
    hideLoading();
  }
}

async function resetConfig(): Promise<void> {
  showLoading('Restoring default configuration...');
  try {
    const res = await postConfig({ _reset: true }, getAdminKey());
    if (res.ok) {
      showToast('Configuration reset to factory defaults.');
      void fetchConfig();
    } else {
      showToast('Error: ' + (res.data.error || 'Reset failed.'), 'error');
    }
  } catch {
    showToast('Failed to reset configuration.', 'error');
  } finally {
    hideLoading();
  }
}

// ── System Health ────────────────────────────────────────────────────────────

async function fetchHealth(): Promise<void> {
  const statusEl = document.getElementById('system-health-status');
  const squareEl = document.getElementById('system-health-square');
  const badgeEl = document.getElementById('system-health-badge');
  const versionEl = document.getElementById('engine-version');
  const fbCountEl = document.getElementById('system-feedback-count');

  try {
    const res = await getHealth();
    if (!res.ok) throw new Error('Health request failed');
    const data = res.data;
    if (statusEl) statusEl.textContent = 'Engine online';
    squareEl?.classList.add('ready');
    if (badgeEl) {
      badgeEl.className = 'verdict-tag authentic';
      badgeEl.textContent = 'STATUS: ' + (data.status || 'ok').toUpperCase();
    }
    if (versionEl) versionEl.textContent = data.engine || 'deepfake_detection_v2_adaptive';
    if (fbCountEl) {
      fbCountEl.textContent = `${data.learning?.feedback?.total_records ?? 0} verified records`;
    }
  } catch (err) {
    if (statusEl) statusEl.textContent = 'Engine offline';
    squareEl?.classList.remove('ready');
    if (badgeEl) {
      badgeEl.className = 'verdict-tag error';
      badgeEl.textContent = 'STATUS: OFFLINE';
    }
    if (versionEl) versionEl.textContent = 'Unavailable';
    if (fbCountEl) fbCountEl.textContent = 'Unavailable';
    console.warn('Could not fetch health:', err);
  }
}

// ── Boot ─────────────────────────────────────────────────────────────────────

function bindEvents(): void {
  initThemeControls();

  document.getElementById('mobile-menu-btn')?.addEventListener('click', toggleMobileMenu);
  document.querySelectorAll('[data-page]').forEach((el) => {
    el.addEventListener('click', (e) => {
      e.preventDefault();
      const page = el.getAttribute('data-page');
      if (page) navigateTo(page);
    });
  });
  document.querySelectorAll('[data-nav-target]').forEach((el) => {
    el.addEventListener('click', (e) => {
      e.preventDefault();
      const page = el.getAttribute('data-nav-target');
      if (page) navigateTo(page);
    });
  });

  window.addEventListener('hashchange', () => {
    const hashPage = window.location.hash.replace(/^#/, '');
    if (VALID_PAGES.has(hashPage as PageId)) {
      navigateTo(hashPage, false);
    }
  });

  // Single upload
  const dropZone = byId('drop-zone');
  const fileInput = byId<HTMLInputElement>('file-input');
  ['dragenter', 'dragover', 'dragleave', 'drop'].forEach((ev) => {
    dropZone.addEventListener(ev, preventDefaults, false);
    document.body.addEventListener(ev, preventDefaults, false);
  });
  dropZone.addEventListener('click', (e) => {
    if (e.target !== fileInput) fileInput.click();
  });
  dropZone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fileInput.click();
    }
  });
  dropZone.addEventListener('dragover', () => dropZone.classList.add('drag-over'));
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop', (e) => {
    dropZone.classList.remove('drag-over');
    const dt = (e as DragEvent).dataTransfer;
    if (dt?.files.length) handleFileChosen(dt.files[0]);
  });
  fileInput.addEventListener('change', () => {
    if (fileInput.files?.length) handleFileChosen(fileInput.files[0]);
  });
  document.getElementById('clear-file-btn')?.addEventListener('click', clearSelectedFile);
  byId('analyze-btn').addEventListener('click', () => void runSingleAnalyze());
  document.getElementById('copy-hash-btn')?.addEventListener('click', copyResultHash);

  // Batch upload
  const batchDropzone = byId('batch-dropzone');
  const batchFileInput = byId<HTMLInputElement>('batch-file-input');
  ['dragenter', 'dragover', 'dragleave', 'drop'].forEach((ev) => {
    batchDropzone.addEventListener(ev, preventDefaults, false);
  });
  batchDropzone.addEventListener('click', (e) => {
    if (e.target !== batchFileInput) batchFileInput.click();
  });
  batchDropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      batchFileInput.click();
    }
  });
  batchDropzone.addEventListener('dragover', () => batchDropzone.classList.add('drag-over'));
  batchDropzone.addEventListener('dragleave', () => batchDropzone.classList.remove('drag-over'));
  batchDropzone.addEventListener('drop', (e) => {
    batchDropzone.classList.remove('drag-over');
    const dt = (e as DragEvent).dataTransfer;
    if (dt?.files) handleBatchFiles(Array.from(dt.files));
  });
  batchFileInput.addEventListener('change', () => {
    if (batchFileInput.files) handleBatchFiles(Array.from(batchFileInput.files));
  });
  byId('batch-clear-btn').addEventListener('click', clearBatchQueue);
  byId('batch-analyze-btn').addEventListener('click', () => void runBatchAnalyze());

  // Feedback, learning, tuning
  byId('toggle-authentic').addEventListener('click', () => selectVerdict('authentic'));
  byId('toggle-deepfake').addEventListener('click', () => selectVerdict('deepfake'));
  byId<HTMLFormElement>('feedback-form').addEventListener('submit', (e) => void handleFeedbackSubmit(e));
  byId('retrain-btn').addEventListener('click', () => void handleRetrain());
  document.getElementById('reset-config-btn')?.addEventListener('click', () => void resetConfig());
  document.getElementById('save-config-btn')?.addEventListener('click', () => void saveConfig());
}

bindEvents();
const initialHash = window.location.hash.replace(/^#/, '');
if (VALID_PAGES.has(initialHash as PageId) && initialHash !== 'upload') {
  navigateTo(initialHash, false);
}
void fetchHealth();
