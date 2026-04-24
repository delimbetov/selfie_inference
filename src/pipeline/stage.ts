import type { BrowserMatrixTarget, PipelineStageReport } from './types';

function resolveBrowserTarget(): BrowserMatrixTarget {
  const ua = navigator.userAgent.toLowerCase();
  if (ua.includes('chrome') || ua.includes('chromium')) {
    return 'chromium';
  }
  if (ua.includes('safari') || ua.includes('webkit')) {
    return 'webkit';
  }
  return 'unknown';
}

export function createStageReport(input: Omit<PipelineStageReport, 'timestamp' | 'browser'>): PipelineStageReport {
  return {
    ...input,
    browser: resolveBrowserTarget(),
    timestamp: new Date().toISOString()
  };
}
