import { YuNetCapabilityLab } from './pipeline/pipeline';
import type { DetectionRow, PipelineStageReport, RuntimeMode } from './pipeline/types';

type CapabilityPayload = {
  generatedAt: string;
  mode: RuntimeMode;
  totalStages: number;
  failingStages: string[];
  gpuMissingStages: string[];
  reports: PipelineStageReport[];
};

type YuNetDiagnostics = {
  getMode: () => RuntimeMode;
  setMode: (mode: RuntimeMode) => RuntimeMode;
  getGuardCounters: () => { textureReadbacks: number; bufferMapReads: number; cpuTensorMaterializations: number };
  getStageReports: () => PipelineStageReport[];
  getLatestDetections: () => DetectionRow[];
  clearStageReports: () => void;
  runStage01WebGpuDevice: () => Promise<PipelineStageReport>;
  runStage02ModelSourceIntegrity: () => Promise<PipelineStageReport>;
  runStage03IngestGpuTexture: (fixture?: string) => Promise<PipelineStageReport>;
  runStage04PreprocessPad32: () => Promise<PipelineStageReport>;
  runStage05PreprocessTensorLayout: () => Promise<PipelineStageReport>;
  runStage06OrtWebGpuOnly: () => Promise<PipelineStageReport>;
  runStage07RawHeadContract: () => Promise<PipelineStageReport>;
  runStage08ScoreDecode: () => Promise<PipelineStageReport>;
  runStage09BboxLandmarkDecode: () => Promise<PipelineStageReport>;
  runStage10Nms: () => Promise<PipelineStageReport>;
  runStage11EndToEnd: () => Promise<PipelineStageReport>;
  runStage12ReferenceParity: (fixture?: string) => Promise<PipelineStageReport>;
  runStage13ProductionNoCpuHops: () => Promise<PipelineStageReport>;
  runStage14CapabilityReport: () => Promise<{ report: PipelineStageReport; payload: CapabilityPayload }>;
};

declare global {
  interface Window {
    __yunetDiagnostics?: YuNetDiagnostics;
  }
}

function mountShell(container: HTMLElement): {
  canvas: HTMLCanvasElement;
  statusNode: HTMLParagraphElement;
  infoNode: HTMLParagraphElement;
} {
  container.innerHTML = `
    <main class="shell">
      <section class="panel">
        <p class="eyebrow">Standalone Lab</p>
        <h1>YuNet WebGPU Capability Lab</h1>
        <p class="copy">Scope: YuNet face detector only. Runtime mode defaults to diagnostic.</p>
        <p class="copy" data-testid="lab-status">Initializing…</p>
        <p class="copy" data-testid="lab-info"></p>
        <div class="metrics">
          <span class="metric-pill">Stage tests: 14</span>
          <span class="metric-pill">Model: face_detection_yunet_2023mar.onnx</span>
        </div>
      </section>
      <section class="panel grid">
        <canvas data-testid="lab-canvas" width="640" height="480"></canvas>
      </section>
    </main>
  `;

  const canvas = container.querySelector<HTMLCanvasElement>('[data-testid="lab-canvas"]');
  const statusNode = container.querySelector<HTMLParagraphElement>('[data-testid="lab-status"]');
  const infoNode = container.querySelector<HTMLParagraphElement>('[data-testid="lab-info"]');

  if (!canvas || !statusNode || !infoNode) {
    throw new Error('Failed to mount lab shell.');
  }

  return { canvas, statusNode, infoNode };
}

function summarize(report: PipelineStageReport): string {
  const state = report.pass ? 'PASS' : 'FAIL';
  const capability = report.gpuCapable ? 'GPU-capable' : 'GPU-gap';
  return `${report.stageId}: ${state} · ${capability}${report.failureReason ? ` · ${report.failureReason}` : ''}`;
}

export async function initializeYuNetLab(container: HTMLElement): Promise<void> {
  const { canvas, statusNode, infoNode } = mountShell(container);
  const lab = new YuNetCapabilityLab(canvas);
  await lab.initialize();

  const firstReport = await lab.runStage01WebGpuDevice();
  statusNode.textContent = summarize(firstReport);
  infoNode.textContent = 'Call window.__yunetDiagnostics.runStageXX... from tests to execute isolated capability checks.';

  window.__yunetDiagnostics = {
    getMode: () => lab.getMode(),
    setMode: (mode) => {
      lab.setMode(mode);
      return lab.getMode();
    },
    getGuardCounters: () => lab.getGuardCounters(),
    getStageReports: () => lab.getReports(),
    getLatestDetections: () => lab.getLatestDetections(),
    clearStageReports: () => lab.clearReports(),

    runStage01WebGpuDevice: async () => {
      const report = await lab.runStage01WebGpuDevice();
      statusNode.textContent = summarize(report);
      return report;
    },
    runStage02ModelSourceIntegrity: async () => {
      const report = await lab.runStage02ModelSourceIntegrity();
      statusNode.textContent = summarize(report);
      return report;
    },
    runStage03IngestGpuTexture: async (fixture) => {
      const report = await lab.runStage03IngestGpuTexture(fixture);
      statusNode.textContent = summarize(report);
      return report;
    },
    runStage04PreprocessPad32: async () => {
      const report = await lab.runStage04PreprocessPad32();
      statusNode.textContent = summarize(report);
      return report;
    },
    runStage05PreprocessTensorLayout: async () => {
      const report = await lab.runStage05PreprocessTensorLayout();
      statusNode.textContent = summarize(report);
      return report;
    },
    runStage06OrtWebGpuOnly: async () => {
      const report = await lab.runStage06OrtWebGpuOnly();
      statusNode.textContent = summarize(report);
      return report;
    },
    runStage07RawHeadContract: async () => {
      const report = await lab.runStage07RawHeadContract();
      statusNode.textContent = summarize(report);
      return report;
    },
    runStage08ScoreDecode: async () => {
      const report = await lab.runStage08ScoreDecode();
      statusNode.textContent = summarize(report);
      return report;
    },
    runStage09BboxLandmarkDecode: async () => {
      const report = await lab.runStage09BboxLandmarkDecode();
      statusNode.textContent = summarize(report);
      return report;
    },
    runStage10Nms: async () => {
      const report = await lab.runStage10Nms();
      statusNode.textContent = summarize(report);
      return report;
    },
    runStage11EndToEnd: async () => {
      const report = await lab.runStage11EndToEnd();
      statusNode.textContent = summarize(report);
      return report;
    },
    runStage12ReferenceParity: async (fixture) => {
      const report = await lab.runStage12ReferenceParity(fixture);
      statusNode.textContent = summarize(report);
      return report;
    },
    runStage13ProductionNoCpuHops: async () => {
      const report = await lab.runStage13ProductionNoCpuHops();
      statusNode.textContent = summarize(report);
      return report;
    },
    runStage14CapabilityReport: async () => {
      const payload = await lab.runStage14CapabilityReport();
      statusNode.textContent = summarize(payload.report);
      infoNode.textContent = `Generated capability payload with ${payload.payload.totalStages} stage entries.`;
      return payload as { report: PipelineStageReport; payload: CapabilityPayload };
    }
  };
}
