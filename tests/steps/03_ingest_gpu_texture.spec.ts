import { expect, test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage } from '../helpers/browser-diagnostics';
import { writeStageRecord } from '../helpers/stage-reporter';

test('03_ingest_gpu_texture', async ({ labPage }, testInfo) => {
  const report = await runStage(labPage, 'runStage03IngestGpuTexture', 'largest_selfie.jpg');
  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '03_ingest_gpu_texture');
    return;
  }

  expectStageIdentity(report, '03_ingest_gpu_texture');
  expectStagePass(report);
  expect(report.gpuCapable).toBe(true);
  expect(report.usedCpu).toBe(false);
  expect(Number(report.metrics?.width ?? 0)).toBeGreaterThan(0);
  expect(Number(report.metrics?.height ?? 0)).toBeGreaterThan(0);
});
