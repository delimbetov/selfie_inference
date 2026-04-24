import { expect, test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage } from '../helpers/browser-diagnostics';
import { writeStageRecord } from '../helpers/stage-reporter';

test('11_end_to_end_gpu_pipeline', async ({ labPage }, testInfo) => {
  const report = await runStage(labPage, 'runStage11EndToEnd');

  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '11_end_to_end_gpu_pipeline');
    return;
  }

  expectStageIdentity(report, '11_end_to_end_gpu_pipeline');
  expectStagePass(report);
  expect(report.gpuCapable).toBe(true);
  expect(report.usedCpu).toBe(true);
  expect(Number(report.metrics?.finalCount ?? 0)).toBeGreaterThan(0);
  expect(Number(report.metrics?.maxCandidateScore ?? 0)).toBeGreaterThan(0.6);
  expect(Number(report.metrics?.ortPreprocessMax ?? 0)).toBeGreaterThan(0);
  expect(Number(report.metrics?.rawObj8Max ?? 0)).toBeGreaterThan(0.9);
});
