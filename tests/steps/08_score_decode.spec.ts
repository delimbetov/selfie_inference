import { expect, test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage } from '../helpers/browser-diagnostics';
import { writeStageRecord } from '../helpers/stage-reporter';

test('08_score_decode', async ({ labPage }, testInfo) => {
  const report = await runStage(labPage, 'runStage08ScoreDecode');

  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '08_score_decode');
    return;
  }

  expectStageIdentity(report, '08_score_decode');
  expectStagePass(report);
  expect(report.gpuCapable).toBe(true);
  expect(report.usedCpu).toBe(true);
  expect(Number(report.metrics?.sampleCount ?? 0)).toBeGreaterThan(0);
  expect(Number(report.metrics?.maxAbsError ?? Number.POSITIVE_INFINITY)).toBeLessThan(1e-5);
});
