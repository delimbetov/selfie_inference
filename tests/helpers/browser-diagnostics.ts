import type { Page } from '@playwright/test';

export type StageReport = {
  stageId: string;
  pass: boolean;
  gpuCapable: boolean;
  usedCpu: boolean;
  failureReason?: string;
  metrics?: Record<string, unknown>;
  browser?: string;
  timestamp: string;
};

const METHOD_TO_STAGE_ID: Record<string, string> = {
  runStage01WebGpuDevice: '01_webgpu_device',
  runStage02ModelSourceIntegrity: '02_model_source_integrity',
  runStage03IngestGpuTexture: '03_ingest_gpu_texture',
  runStage04PreprocessPad32: '04_preprocess_pad32',
  runStage05PreprocessTensorLayout: '05_preprocess_tensor_layout',
  runStage06OrtWebGpuOnly: '06_ort_webgpu_only',
  runStage07RawHeadContract: '07_raw_head_contract',
  runStage08ScoreDecode: '08_score_decode',
  runStage09BboxLandmarkDecode: '09_bbox_landmark_decode',
  runStage10Nms: '10_nms',
  runStage11EndToEnd: '11_end_to_end_gpu_pipeline',
  runStage12ReferenceParity: '12_reference_model_parity',
  runStage13ProductionNoCpuHops: '13_production_no_cpu_hops'
};

export async function waitForDiagnostics(page: Page): Promise<void> {
  await page.waitForFunction(() => Boolean((window as any).__yunetDiagnostics), null, { timeout: 60000 });
}

export async function runStage(page: Page, method: string, ...args: unknown[]): Promise<StageReport> {
  try {
    return await page.evaluate(
      async ({ methodName, methodArgs }) => {
        const host = (window as Window & { __yunetDiagnostics?: Record<string, (...a: unknown[]) => Promise<unknown>> })
          .__yunetDiagnostics;
        if (!host) {
          throw new Error('Diagnostics host unavailable.');
        }

        const fn = host[methodName];
        if (typeof fn !== 'function') {
          throw new Error(`Diagnostics method not found: ${methodName}`);
        }

        const result = await fn(...methodArgs);
        return result as StageReport;
      },
      { methodName: method, methodArgs: args }
    );
  } catch (error: unknown) {
    return {
      stageId: METHOD_TO_STAGE_ID[method] ?? method,
      pass: false,
      gpuCapable: false,
      usedCpu: false,
      failureReason: error instanceof Error ? error.message : String(error),
      timestamp: new Date().toISOString(),
      browser: 'unknown'
    };
  }
}

export async function runStage14(page: Page): Promise<{ report: StageReport; payload: Record<string, unknown> }> {
  return page.evaluate(async () => {
    const host = (window as Window & {
      __yunetDiagnostics?: {
        runStage14CapabilityReport?: () => Promise<{ report: StageReport; payload: Record<string, unknown> }>;
      };
    }).__yunetDiagnostics;

    if (!host?.runStage14CapabilityReport) {
      throw new Error('Stage 14 diagnostics method unavailable.');
    }

    return host.runStage14CapabilityReport();
  });
}
