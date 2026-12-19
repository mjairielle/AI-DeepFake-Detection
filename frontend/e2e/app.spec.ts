import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { expect, test, type Page } from '@playwright/test';

let sampleJpegPath = '';
let tempDir = '';

test.beforeAll(() => {
  tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'deepscan-pw-'));
  sampleJpegPath = path.join(tempDir, 'sample.jpg');
  // Generate a real 64x64 JPEG via the project venv so OpenCV and Pillow decode it cleanly.
  execFileSync('../.venv/bin/python', [
    '-c',
    `from PIL import Image; Image.new("RGB", (64, 64), (110, 130, 150)).save(${JSON.stringify(sampleJpegPath)}, format="JPEG")`,
  ]);
});

test.afterAll(() => {
  if (tempDir) {
    fs.rmSync(tempDir, { recursive: true, force: true });
  }
});

function trackErrors(page: Page): { consoleErrors: string[]; pageErrors: string[] } {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  // Keep tests deterministic offline in sandboxed environments without masking app errors.
  void page.route('https://fonts.googleapis.com/**', (route) =>
    route.fulfill({ status: 200, contentType: 'text/css', body: '' }),
  );
  void page.route('https://fonts.gstatic.com/**', (route) =>
    route.fulfill({ status: 200, contentType: 'font/woff2', body: '' }),
  );
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      consoleErrors.push(msg.text());
    }
  });
  page.on('pageerror', (err) => {
    pageErrors.push(err.message);
  });
  return { consoleErrors, pageErrors };
}

test('shell styling, theme toggle, and navigation across all tabs', async ({ page }) => {
  const { consoleErrors, pageErrors } = trackErrors(page);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/');

  await expect(page.getByRole('heading', { name: 'Forensic deepfake detection' })).toBeVisible();
  for (const spec of ['5 decoders', '17 formats', '500 MB max', 'SHA-256 verified']) {
    await expect(page.locator('.spec-pill', { hasText: spec })).toBeVisible();
  }

  const analyzeNav = page.locator('.desktop-nav .nav-link[data-page="upload"]');
  await expect(analyzeNav).toHaveAttribute('aria-current', 'page');

  const analyzeBtn = page.getByRole('button', { name: 'Analyze file' });
  await expect(analyzeBtn).toHaveCSS('background-color', 'rgb(253, 200, 0)');

  // Theme toggle checks
  const darkBtn = page.locator('#theme-dark-btn');
  const lightBtn = page.locator('#theme-light-btn');
  await darkBtn.click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await expect(darkBtn).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('#meta-theme-color')).toHaveAttribute('content', '#111722');

  await lightBtn.click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  await expect(lightBtn).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('#meta-theme-color')).toHaveAttribute('content', '#FBFBF9');

  // Navigate across all 7 tabs
  await page.locator('.desktop-nav .nav-link[data-page="results"]').click();
  await expect(page.locator('#results-empty-state')).toBeVisible();

  await page.locator('.desktop-nav .nav-link[data-page="batch"]').click();
  await expect(page.locator('#page-batch')).toBeVisible();

  await page.locator('.desktop-nav .nav-link[data-page="feedback"]').click();
  await expect(page.locator('#page-feedback')).toBeVisible();

  await page.locator('.desktop-nav .nav-link[data-page="learning"]').click();
  await expect(page.locator('#page-learning')).toBeVisible();

  await page.locator('.desktop-nav .nav-link[data-page="tuning"]').click();
  await expect(page.locator('#page-tuning')).toBeVisible();

  await page.locator('.desktop-nav .nav-link[data-page="system"]').click();
  await expect(page.locator('#system-health-status')).toHaveText('Engine online');
  await expect(page.locator('#system-health-badge')).toHaveText('STATUS: OK');

  await analyzeNav.click();
  await expect(page.locator('#page-upload')).toBeVisible();

  expect(consoleErrors).toEqual([]);
  expect(pageErrors).toEqual([]);
});

test('single image analyze, results rendering, feedback validation, and duplicate handling', async ({
  page,
}) => {
  const { consoleErrors, pageErrors } = trackErrors(page);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/');

  await page.locator('#file-input').setInputFiles(sampleJpegPath);
  await expect(page.locator('#file-manifest-card')).toBeVisible();
  await expect(page.locator('#manifest-name')).toHaveText('sample.jpg');

  await page.getByRole('button', { name: 'Analyze file' }).click();

  await expect(page.locator('#page-results')).toBeVisible();
  await expect(page.locator('#results-content')).toBeVisible();
  await expect(page.locator('#result-prob-pct')).toHaveText(/^\d+%$/);
  await expect(page.locator('#result-verdict-badge')).not.toHaveText('PENDING');
  await expect(page.locator('#result-file-hash')).toHaveText(/^[a-f0-9]{64}$/);
  await expect(page.locator('#result-scores-container .score-row').first()).toBeVisible();

  // Go to feedback with hash populated
  await page.getByRole('button', { name: 'Submit feedback' }).click();
  await expect(page.locator('#page-feedback')).toBeVisible();
  await expect(page.locator('#fb-hash')).toHaveValue(/^[a-f0-9]{64}$/);

  // Submitting without selecting ground truth verdict shows inline error
  await page.locator('#feedback-form button[type="submit"]').click();
  await expect(page.locator('#feedback-error-box')).toBeVisible();
  await expect(page.locator('#feedback-error-msg')).toContainText('Select a ground truth verdict');

  await page.locator('#toggle-authentic').click();
  await expect(page.locator('#toggle-authentic')).toHaveAttribute('aria-pressed', 'true');

  // Mock 409 duplicate response so real SQLite DB is not mutated
  await page.route('**/api/feedback', async (route) => {
    await route.fulfill({
      status: 409,
      contentType: 'application/json',
      body: JSON.stringify({
        status: 'duplicate_feedback',
        error: 'Feedback for this file has already been recorded.',
      }),
    });
  });
  await page.locator('#feedback-form button[type="submit"]').click();
  await expect(page.locator('#feedback-error-box')).toBeVisible();
  await expect(page.locator('#feedback-error-msg')).toContainText('already been recorded');

  // Now mock 200 success response -> navigates to Learning
  await page.unroute('**/api/feedback');
  await page.route('**/api/feedback', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ status: 'feedback_recorded' }),
    });
  });
  await page.locator('#feedback-form button[type="submit"]').click();
  await expect(page.locator('#page-learning')).toBeVisible();
  await expect(page.locator('#toast-container')).toContainText('Calibration record registered');

  // The intentional 409 test produces a browser network console error; ignore only that expected 409 message.
  const unexpectedConsoleErrors = consoleErrors.filter((e) => !e.includes('409'));
  expect(unexpectedConsoleErrors).toEqual([]);
  expect(pageErrors).toEqual([]);
});

test('batch upload reports unsupported file as error instead of suspicious', async ({ page }) => {
  const { consoleErrors, pageErrors } = trackErrors(page);
  const badTxtPath = path.join(tempDir, 'notes.txt');
  fs.writeFileSync(badTxtPath, 'not a media file');

  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/#batch');

  await page.locator('#batch-file-input').setInputFiles([sampleJpegPath, badTxtPath]);
  await expect(page.locator('#batch-queue-count')).toHaveText('2 files queued');

  await page.getByRole('button', { name: 'Analyze batch' }).click();
  await expect(page.locator('#batch-results-panel')).toBeVisible();

  const rows = page.locator('#batch-results-body tr');
  await expect(rows).toHaveCount(2);
  await expect(rows.nth(0)).toContainText('sample.jpg');
  await expect(rows.nth(1)).toContainText('notes.txt');
  await expect(rows.nth(1).locator('.verdict-tag.error')).toHaveText('error');
  await expect(page.locator('#batch-summary-metrics')).toContainText('Errors: 1');

  expect(consoleErrors).toEqual([]);
  expect(pageErrors).toEqual([]);
});

test('tuning save/reset, read-only & admin-key modes, and non-JSON 502 error handling', async ({
  page,
}) => {
  const { consoleErrors, pageErrors } = trackErrors(page);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto('/#tuning');

  // Real backend save & reset (server runs with ALLOW_PUBLIC_CONFIG=true)
  await expect(page.locator('#tuning-panels-container .tuning-section').first()).toBeVisible();
  await page.getByRole('button', { name: 'Save configuration' }).click();
  await expect(page.locator('#toast-container')).toContainText('updated successfully');

  await page.getByRole('button', { name: 'Reset defaults' }).click();
  await expect(page.locator('#toast-container')).toContainText('reset to factory defaults');

  // Capture a real config payload for mocked auth states
  const realCfgResp = await page.request.get('/api/config');
  const realCfgBody = (await realCfgResp.json()) as { config: Record<string, unknown> };

  // Read-only mode
  await page.route('**/api/config', async (route) => {
    if (route.request().method() === 'GET') {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          config: realCfgBody.config,
          write_enabled: false,
          admin_key_required: false,
        }),
      });
    } else {
      await route.continue();
    }
  });
  await page.locator('.desktop-nav .nav-link[data-page="system"]').click();
  await page.locator('.desktop-nav .nav-link[data-page="tuning"]').click();
  await expect(page.locator('#tuning-auth-notice')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Save configuration' })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Reset defaults' })).toBeDisabled();

  // Admin-key mode sends X-Admin-Key header on Save
  let capturedAdminHeader = '';
  await page.unroute('**/api/config');
  await page.route('**/api/config', async (route) => {
    if (route.request().method() === 'GET') {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          config: realCfgBody.config,
          write_enabled: false,
          admin_key_required: true,
        }),
      });
    } else {
      capturedAdminHeader = route.request().headers()['x-admin-key'] || '';
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ status: 'success', config: realCfgBody.config }),
      });
    }
  });
  await page.locator('.desktop-nav .nav-link[data-page="system"]').click();
  await page.locator('.desktop-nav .nav-link[data-page="tuning"]').click();
  await expect(page.locator('#tuning-admin-key-box')).toBeVisible();
  await page.locator('#tuning-admin-key').fill('test-admin-key');
  await page.getByRole('button', { name: 'Save configuration' }).click();
  await expect.poll(() => capturedAdminHeader).toBe('test-admin-key');

  // Non-JSON 502 HTML response from proxy shows HTTP status text instead of SyntaxError
  await page.route('**/api/analyze', async (route) => {
    await route.fulfill({
      status: 502,
      contentType: 'text/html',
      body: '<html><body>502 Bad Gateway</body></html>',
    });
  });
  await page.locator('.desktop-nav .nav-link[data-page="upload"]').click();
  await page.locator('#file-input').setInputFiles(sampleJpegPath);
  await page.getByRole('button', { name: 'Analyze file' }).click();
  await expect(page.locator('#analyze-error-box')).toBeVisible();
  await expect(page.locator('#analyze-error-msg')).toContainText('Bad Gateway');
  await expect(page.locator('#analyze-error-msg')).not.toContainText('Backend offline');

  const unexpectedConsoleErrors = consoleErrors.filter((e) => !e.includes('502'));
  expect(unexpectedConsoleErrors).toEqual([]);
  expect(pageErrors).toEqual([]);
});

test('responsive viewports have no horizontal overflow and mobile drawer works', async ({ page }) => {
  const { consoleErrors, pageErrors } = trackErrors(page);
  const viewports = [
    { width: 1440, height: 900 },
    { width: 768, height: 1024 },
    { width: 390, height: 844 },
    { width: 320, height: 568 },
  ];

  for (const vp of viewports) {
    await page.setViewportSize(vp);
    for (const hash of ['upload', 'batch', 'tuning', 'system']) {
      await page.goto(`/#${hash}`);
      const overflow = await page.evaluate(() => ({
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
      }));
      expect(
        overflow.scrollWidth,
        `Overflow at ${vp.width}x${vp.height} on #${hash}: ${overflow.scrollWidth} > ${overflow.innerWidth}`,
      ).toBeLessThanOrEqual(overflow.innerWidth);
    }
  }

  // Mobile drawer check at 390x844
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/#upload');
  const menuBtn = page.locator('#mobile-menu-btn');
  await expect(menuBtn).toBeVisible();
  const box = await menuBtn.boundingBox();
  expect(box).not.toBeNull();
  expect(box!.width).toBeGreaterThanOrEqual(44);
  expect(box!.height).toBeGreaterThanOrEqual(44);

  await menuBtn.click();
  await expect(menuBtn).toHaveAttribute('aria-expanded', 'true');
  await page.locator('#mobile-nav-drawer .nav-link-mobile[data-page="system"]').click();
  await expect(page.locator('#page-system')).toBeVisible();
  await expect(menuBtn).toHaveAttribute('aria-expanded', 'false');

  expect(consoleErrors).toEqual([]);
  expect(pageErrors).toEqual([]);
});
