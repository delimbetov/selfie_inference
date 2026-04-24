import './style.css';
import { initializeYuNetLab } from './app';
import type { PipelineStageReport } from './pipeline/types';

const root = document.querySelector<HTMLDivElement>('#app');

if (!root) {
  throw new Error('Expected #app root.');
}

function createUnavailableStage(stageId: string, reason: string): PipelineStageReport {
  return {
    stageId,
    pass: false,
    gpuCapable: false,
    usedCpu: false,
    failureReason: reason,
    timestamp: new Date().toISOString(),
    browser: 'unknown'
  };
}

initializeYuNetLab(root).catch((error: unknown) => {
  const message = error instanceof Error ? error.message : String(error);
  const reports: Array<ReturnType<typeof createUnavailableStage>> = [];
  const unavailable = (stageId: string) => {
    const report = createUnavailableStage(stageId, message);
    reports.push(report);
    return report;
  };

  const stageMethods: Record<string, () => Promise<unknown>> = {
    runStage01WebGpuDevice: async () => unavailable('01_webgpu_device'),
    runStage02ModelSourceIntegrity: async () => unavailable('02_model_source_integrity'),
    runStage03IngestGpuTexture: async () => unavailable('03_ingest_gpu_texture'),
    runStage04PreprocessPad32: async () => unavailable('04_preprocess_pad32'),
    runStage05PreprocessTensorLayout: async () => unavailable('05_preprocess_tensor_layout'),
    runStage06OrtWebGpuOnly: async () => unavailable('06_ort_webgpu_only'),
    runStage07RawHeadContract: async () => unavailable('07_raw_head_contract'),
    runStage08ScoreDecode: async () => unavailable('08_score_decode'),
    runStage09BboxLandmarkDecode: async () => unavailable('09_bbox_landmark_decode'),
    runStage10Nms: async () => unavailable('10_nms'),
    runStage11EndToEnd: async () => unavailable('11_end_to_end_gpu_pipeline'),
    runStage12ReferenceParity: async () => unavailable('12_reference_model_parity'),
    runStage13ProductionNoCpuHops: async () => unavailable('13_production_no_cpu_hops'),
    runStage14CapabilityReport: async () => {
      const report = unavailable('14_capability_report');
      return {
        report,
        payload: {
          generatedAt: new Date().toISOString(),
          mode: 'diagnostic',
          totalStages: reports.length,
          failingStages: reports.map((entry) => String(entry.stageId)),
          gpuMissingStages: reports.map((entry) => String(entry.stageId)),
          reports
        }
      };
    }
  };

  (window as any).__yunetDiagnostics = {
    getMode: () => 'diagnostic',
    setMode: () => 'diagnostic',
    getGuardCounters: () => ({ textureReadbacks: 0, bufferMapReads: 0, cpuTensorMaterializations: 0 }),
    getStageReports: () => reports,
    getLatestDetections: () => [],
    clearStageReports: () => {
      reports.length = 0;
    },
    ...stageMethods
  };

  root.innerHTML = `
    <main class="shell">
      <section class="panel panel-error" data-testid="boot-error">
        <p class="eyebrow">Launch Failed</p>
        <h1>YuNet capability lab failed to initialize.</h1>
        <p class="copy">${message}</p>
      </section>
    </main>
  `;
  console.error(error);
});
