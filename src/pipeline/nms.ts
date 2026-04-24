import type { DetectionRow } from './types';

function intersectionOverUnion(a: DetectionRow, b: DetectionRow): number {
  const ax1 = a[0];
  const ay1 = a[1];
  const ax2 = a[0] + a[2];
  const ay2 = a[1] + a[3];

  const bx1 = b[0];
  const by1 = b[1];
  const bx2 = b[0] + b[2];
  const by2 = b[1] + b[3];

  const interX1 = Math.max(ax1, bx1);
  const interY1 = Math.max(ay1, by1);
  const interX2 = Math.min(ax2, bx2);
  const interY2 = Math.min(ay2, by2);

  const interW = Math.max(0, interX2 - interX1);
  const interH = Math.max(0, interY2 - interY1);
  const interArea = interW * interH;

  const areaA = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);
  const areaB = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1);
  const denom = areaA + areaB - interArea;

  return denom <= 0 ? 0 : interArea / denom;
}

export function nmsCpu(rows: DetectionRow[], iouThreshold: number, topK: number): DetectionRow[] {
  const sorted = [...rows].sort((a, b) => b[14] - a[14]);
  const kept: DetectionRow[] = [];

  for (const candidate of sorted) {
    let suppressed = false;
    for (const existing of kept) {
      if (intersectionOverUnion(candidate, existing) > iouThreshold) {
        suppressed = true;
        break;
      }
    }

    if (!suppressed) {
      kept.push(candidate);
    }

    if (kept.length >= topK) {
      break;
    }
  }

  return kept;
}

export function iouForRows(a: DetectionRow, b: DetectionRow): number {
  return intersectionOverUnion(a, b);
}
