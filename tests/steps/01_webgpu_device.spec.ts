import { expect, test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage } from '../helpers/browser-diagnostics';
import { writeStageRecord } from '../helpers/stage-reporter';

test('01_webgpu_device', async ({ labPage }, testInfo) => {
  const report = await runStage(labPage, 'runStage01WebGpuDevice');
  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '01_webgpu_device');
    return;
  }

  expectStageIdentity(report, '01_webgpu_device');
  expectStagePass(report);
  expect(report.gpuCapable).toBe(true);
  expect(report.usedCpu).toBe(false);
  expect(String(report.metrics?.preferredFormat ?? '')).not.toEqual('none');
});
