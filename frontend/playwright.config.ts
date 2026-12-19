import { defineConfig, devices } from '@playwright/test';

export default defineConfig({
  testDir: './e2e',
  timeout: 30_000,
  retries: 0,
  reporter: 'list',
  use: {
    baseURL: 'http://127.0.0.1:5055',
    trace: 'on-first-retry',
  },
  projects: [
    {
      name: 'chromium',
      use: { ...devices['Desktop Chrome'] },
    },
  ],
  webServer: {
    command: 'HOST=127.0.0.1 PORT=5055 ALLOW_PUBLIC_CONFIG=true ../.venv/bin/python ../main.py',
    url: 'http://127.0.0.1:5055/api/health',
    reuseExistingServer: false,
    timeout: 30_000,
  },
});
