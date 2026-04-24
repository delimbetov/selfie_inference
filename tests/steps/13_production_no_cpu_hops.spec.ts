import { test } from '../helpers/lab-fixture';

import { expectStageIdentity, expectStagePass, expectWebGpuUnavailableFallback } from '../helpers/assertions';
import { runStage } from '../helpers/browser-diagnostics';
import { writeStageRecord } from '../helpers/stage-reporter';

test('13_production_no_cpu_hops', async ({ labPage }, testInfo) => {
  const report = await runStage(labPage, 'runStage13ProductionNoCpuHops');
  writeStageRecord(testInfo, { browser: testInfo.project.name, ...report });

  if (testInfo.project.name === 'webkit') {
    expectWebGpuUnavailableFallback(report, '13_production_no_cpu_hops');
    return;
  }

  expectStageIdentity(report, '13_production_no_cpu_hops');
  expectStagePass(report);
});
