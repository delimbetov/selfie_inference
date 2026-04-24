import { expect, test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage } from '../helpers/browser-diagnostics';
import { writeStageRecord } from '../helpers/stage-reporter';

test('04_preprocess_pad32', async ({ labPage }, testInfo) => {
  await runStage(labPage, 'runStage03IngestGpuTexture', 'largest_selfie.jpg');
  const report = await runStage(labPage, 'runStage04PreprocessPad32');
  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '04_preprocess_pad32');
    return;
  }

  expectStageIdentity(report, '04_preprocess_pad32');
  expectStagePass(report);
  expect(report.gpuCapable).toBe(true);
  expect(report.usedCpu).toBe(false);

  const paddedWidth = Number(report.metrics?.paddedWidth ?? -1);
  const paddedHeight = Number(report.metrics?.paddedHeight ?? -1);
  const elementCount = Number(report.metrics?.nchwElementCount ?? -1);

  expect(paddedWidth % 32).toBe(0);
  expect(paddedHeight % 32).toBe(0);
  expect(elementCount).toBeGreaterThan(0);
});
