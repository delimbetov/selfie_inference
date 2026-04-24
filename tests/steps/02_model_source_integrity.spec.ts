import { expect, test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage } from '../helpers/browser-diagnostics';
import { writeStageRecord } from '../helpers/stage-reporter';

test('02_model_source_integrity', async ({ labPage }, testInfo) => {
  const report = await runStage(labPage, 'runStage02ModelSourceIntegrity');
  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '02_model_source_integrity');
    return;
  }

  expectStageIdentity(report, '02_model_source_integrity');
  expectStagePass(report);
  expect(report.usedCpu).toBe(true);

  const modelPresent = report.metrics?.modelPresent;
  const fixtureCountPresent = Number(report.metrics?.fixtureCountPresent ?? 0);
  const fixtureCountExpected = Number(report.metrics?.fixtureCountExpected ?? -1);
  const modelSha = String(report.metrics?.modelSha256 ?? '');
  const expectedSha = String(report.metrics?.expectedModelSha256 ?? '');

  expect(modelPresent).toBe(true);
  expect(fixtureCountPresent).toBe(fixtureCountExpected);
  expect(modelSha).toEqual(expectedSha);
  expect(String(report.metrics?.sourceRevision ?? '')).toMatch(/^[0-9a-f]{40}$/);
});
