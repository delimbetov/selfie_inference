import { expect, test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage } from '../helpers/browser-diagnostics';
import { writeStageRecord } from '../helpers/stage-reporter';

test('05_preprocess_tensor_layout', async ({ labPage }, testInfo) => {
  await runStage(labPage, 'runStage03IngestGpuTexture', 'largest_selfie.jpg');
  const report = await runStage(labPage, 'runStage05PreprocessTensorLayout');
  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '05_preprocess_tensor_layout');
    return;
  }

  expectStageIdentity(report, '05_preprocess_tensor_layout');
  expectStagePass(report);
  expect(report.gpuCapable).toBe(true);
  expect(report.usedCpu).toBe(true);

  const maxAbsError = Number(report.metrics?.maxAbsError ?? Number.POSITIVE_INFINITY);
  const meanAbsError = Number(report.metrics?.meanAbsError ?? Number.POSITIVE_INFINITY);

  expect(maxAbsError).toBeLessThan(1.5);
  expect(meanAbsError).toBeLessThan(0.2);
});
