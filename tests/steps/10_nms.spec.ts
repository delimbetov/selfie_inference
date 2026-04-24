import { expect, test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage } from '../helpers/browser-diagnostics';
import { writeStageRecord } from '../helpers/stage-reporter';

test('10_nms', async ({ labPage }, testInfo) => {
  const report = await runStage(labPage, 'runStage10Nms');
  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '10_nms');
    return;
  }

  expectStageIdentity(report, '10_nms');
  expectStagePass(report);
  expect(report.gpuCapable).toBe(true);
  expect(report.usedCpu).toBe(true);
  expect(Number(report.metrics?.cpuKeptCount ?? 0)).toBeGreaterThan(0);
  expect(Number(report.metrics?.gpuKeptCount ?? -1)).toBe(Number(report.metrics?.cpuKeptCount ?? -2));
  expect(Number(report.metrics?.meanIoU ?? 0)).toBeGreaterThan(0.999);
  expect(Number(report.metrics?.meanScoreDelta ?? Number.POSITIVE_INFINITY)).toBeLessThan(1e-6);
});
