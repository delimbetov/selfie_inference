import { expect, test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage } from '../helpers/browser-diagnostics';
import { writeStageRecord } from '../helpers/stage-reporter';

test('09_bbox_landmark_decode', async ({ labPage }, testInfo) => {
  const report = await runStage(labPage, 'runStage09BboxLandmarkDecode');
  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '09_bbox_landmark_decode');
    return;
  }

  expectStageIdentity(report, '09_bbox_landmark_decode');
  expectStagePass(report);
  expect(report.gpuCapable).toBe(true);
  expect(report.usedCpu).toBe(true);
  expect(Number(report.metrics?.sampleCount ?? 0)).toBe(3);
  expect(Number(report.metrics?.maxAbsError ?? Number.POSITIVE_INFINITY)).toBeLessThan(1e-4);
});
