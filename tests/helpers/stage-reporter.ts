import fs from 'node:fs';
import path from 'node:path';

import type { TestInfo } from '@playwright/test';

type StageRecord = {
  browser: string;
  stageId: string;
  pass: boolean;
  gpuCapable: boolean;
  usedCpu: boolean;
  failureReason?: string;
  timestamp: string;
  metrics?: Record<string, unknown>;
};

const REPORT_DIR = path.resolve('tests/reports');

function sanitize(value: string): string {
  return value.replace(/[^a-zA-Z0-9_.-]/g, '_');
}

export function writeStageRecord(testInfo: TestInfo, record: StageRecord): void {
  fs.mkdirSync(REPORT_DIR, { recursive: true });

  const browser = sanitize(testInfo.project.name);
  const linePath = path.join(REPORT_DIR, `${browser}-stage-records.jsonl`);
  const stagePath = path.join(REPORT_DIR, `${browser}-${sanitize(record.stageId)}.json`);

  fs.appendFileSync(linePath, `${JSON.stringify(record)}\n`);
  fs.writeFileSync(stagePath, `${JSON.stringify(record, null, 2)}\n`);
}

export function writeCapabilityPayload(testInfo: TestInfo, payload: Record<string, unknown>): void {
  fs.mkdirSync(REPORT_DIR, { recursive: true });
  const browser = sanitize(testInfo.project.name);
  const pathOut = path.join(REPORT_DIR, `${browser}-yunet-gpu-capability-report.json`);
  fs.writeFileSync(pathOut, `${JSON.stringify(payload, null, 2)}\n`);
}
