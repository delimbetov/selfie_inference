import { test as base, expect, type Page } from '@playwright/test';

import { waitForDiagnostics } from './browser-diagnostics';

type LabWorkerFixtures = {
  labPage: Page;
};

export const test = base.extend<{}, LabWorkerFixtures>({
  labPage: [
    async ({ browser }, use) => {
      const context = await browser.newContext();
      const page = await context.newPage();
      await page.goto('/');
      await waitForDiagnostics(page);
      await use(page);
      await context.close();
    },
    { scope: 'worker' }
  ]
});

test.beforeEach(async ({ labPage }) => {
  await labPage.evaluate(() => {
    const host = (window as Window & { __yunetDiagnostics?: { clearStageReports?: () => void } }).__yunetDiagnostics;
    host?.clearStageReports?.();
  });
});

export { expect };
