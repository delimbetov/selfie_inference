import { expect, test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage } from '../helpers/browser-diagnostics';
import { writeStageRecord } from '../helpers/stage-reporter';

test('07_raw_head_contract', async ({ labPage }, testInfo) => {
  const report = await runStage(labPage, 'runStage07RawHeadContract');

  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '07_raw_head_contract');
    return;
  }

  expectStageIdentity(report, '07_raw_head_contract');
  expectStagePass(report);
  expect(report.gpuCapable).toBe(true);
  expect(report.usedCpu).toBe(false);

  const outputNames = String(report.metrics?.outputNames ?? '');
  expect(outputNames).toContain('cls_8');
  expect(outputNames).toContain('obj_8');
  expect(outputNames).toContain('bbox_8');
  expect(outputNames).toContain('kps_8');
  expect(report.metrics?.allFloat32).toBe(true);
  expect(report.metrics?.lastDimContract).toBe(true);
});
