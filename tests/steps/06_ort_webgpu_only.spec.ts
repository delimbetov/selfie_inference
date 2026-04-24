import { expect, test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage } from '../helpers/browser-diagnostics';
import { writeStageRecord } from '../helpers/stage-reporter';

test('06_ort_webgpu_only', async ({ labPage }, testInfo) => {
  const report = await runStage(labPage, 'runStage06OrtWebGpuOnly');
  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '06_ort_webgpu_only');
    return;
  }

  expectStageIdentity(report, '06_ort_webgpu_only');
  expectStagePass(report);
  expect(report.gpuCapable).toBe(true);
  expect(report.usedCpu).toBe(false);
  expect(String(report.metrics?.executionProvider ?? '')).toBe('webgpu');
  expect(Number(report.metrics?.outputCount ?? 0)).toBeGreaterThan(0);
});
