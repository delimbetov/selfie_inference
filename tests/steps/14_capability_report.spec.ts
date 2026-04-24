import { expect, test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage, runStage14 } from '../helpers/browser-diagnostics';
import { writeCapabilityPayload, writeStageRecord } from '../helpers/stage-reporter';

test('14_capability_report', async ({ labPage }, testInfo) => {
  await runStage(labPage, 'runStage01WebGpuDevice');
  await runStage(labPage, 'runStage02ModelSourceIntegrity');
  await runStage(labPage, 'runStage03IngestGpuTexture', 'largest_selfie.jpg');
  await runStage(labPage, 'runStage04PreprocessPad32');

  const { report, payload } = await runStage14(labPage);

  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });
  writeCapabilityPayload(testInfo, payload);

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '14_capability_report');
    expect(Array.isArray(payload.reports)).toBe(true);
    return;
  }

  expectStageIdentity(report, '14_capability_report');
  expectStagePass(report);
  expect(Array.isArray(payload.reports)).toBe(true);
  expect(Number(payload.totalStages ?? 0)).toBeGreaterThanOrEqual(4);
  expect(Array.isArray(payload.failingStages)).toBe(true);
  expect(Array.isArray(payload.gpuMissingStages)).toBe(true);
});
