import { expect, test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage } from '../helpers/browser-diagnostics';
import { writeStageRecord } from '../helpers/stage-reporter';

test('12_reference_model_parity', async ({ labPage }, testInfo) => {
  const report = await runStage(labPage, 'runStage12ReferenceParity', 'largest_selfie.jpg');

  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '12_reference_model_parity');
    return;
  }

  expectStageIdentity(report, '12_reference_model_parity');
  expectStagePass(report);

  const expectedCount = Number(report.metrics?.expectedCount ?? -1);
  const actualCount = Number(report.metrics?.actualCount ?? -2);
  const countDelta = Math.abs(expectedCount - actualCount);
  const meanIoU = Number(report.metrics?.meanIoU ?? Number.NEGATIVE_INFINITY);
  const maxLandmarkMetric = report.metrics?.maxLandmarkErrorPx;
  const maxScoreMetric = report.metrics?.maxScoreAbsError;
  const maxLandmarkErrorPx = maxLandmarkMetric == null ? Number.POSITIVE_INFINITY : Number(maxLandmarkMetric);
  const maxScoreAbsError = maxScoreMetric == null ? Number.POSITIVE_INFINITY : Number(maxScoreMetric);

  expect(expectedCount).toBeGreaterThan(0);
  expect(countDelta).toBeLessThanOrEqual(2);
  expect(meanIoU).toBeGreaterThanOrEqual(0.9);
  expect(maxLandmarkErrorPx).toBeLessThanOrEqual(8);
  expect(maxScoreAbsError).toBeLessThanOrEqual(0.1);
});
