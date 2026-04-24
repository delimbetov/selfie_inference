import { expect } from '@playwright/test';

import type { StageReport } from './browser-diagnostics';

export function expectStageIdentity(report: StageReport, stageId: string): void {
  expect(report.stageId).toBe(stageId);
}

export function expectStagePass(report: StageReport): void {
  expect(report.pass, report.failureReason ?? `${report.stageId} failed`).toBe(true);
}

export function expectWebGpuUnavailableFallback(report: StageReport, stageId: string): void {
  expectStageIdentity(report, stageId);
  expect(report.pass).toBe(false);
  expect(report.gpuCapable).toBe(false);
  expect(report.usedCpu).toBe(false);
  expect(report.failureReason ?? '').toContain('WebGPU is unavailable in this browser.');
}

export function expectStageFail(report: StageReport, reasonPattern?: RegExp): void {
  expect(report.pass).toBe(false);
  if (reasonPattern) {
    expect(report.failureReason ?? '').toMatch(reasonPattern);
  } else {
    expect(report.failureReason ?? '').not.toEqual('');
  }
}
