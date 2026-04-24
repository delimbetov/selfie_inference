import {
  DEFAULT_YUNET_CONFIG,
  LOCKFILE_PUBLIC_PATH,
  MODEL_PUBLIC_PATH,
  REFERENCE_DETECTIONS_PUBLIC_PATH,
  YUNET_OUTPUT_NAMES
} from './constants';
import { decodeAllHeadsCpu, decodeBboxAndLandmarksCpu, decodeBboxAndLandmarksGpu, decodeScoreCpu, decodeScoresGpu } from './decode';
import { createIngestReport, createTextureFromImageBitmap, loadFixtureImageBitmap, type IngestResult } from './ingest';
import { nmsCpu, iouForRows } from './nms';
import {
  createYuNetSessionWebGpu,
  disposeTensorMap,
  isExpectedRawHeadContract,
  runYuNetRawInference,
  runYuNetRawInferenceGpu,
  type OrtHandle,
  type YuNetRawHeadGpu
} from './ort-yunet';
import {
  DETECTION_ROW_FLOATS,
  createDetectionRowBuffer,
  decodeAndNmsAllHeadsGpu,
  disposeDecodeNmsResult,
  gatherSelectedRowsGpu,
  readbackDetections,
  readbackU32,
  runGpuNms,
  type GpuDecodeNmsResult
} from './postprocess-gpu';
import { computePaddedShape, createPreprocessReport, readbackFloatBuffer, runGpuPreprocess } from './preprocess';
import { loadLockedSourceManifest } from '../reference/sources';
import { GpuGuard } from './gpu-guard';
import { createStageReport } from './stage';
import type {
  DecodeCandidateMeta,
  DetectionRow,
  GuardCounters,
  PipelineStageReport,
  ReferenceParityMetrics,
  RuntimeMode,
  SourceIntegrityResult,
  YuNetConfig,
  YuNetRawHeadContract,
  YuNetRawHeads,
  PreprocessResult
} from './types';

async function sha256Hex(input: ArrayBuffer): Promise<string> {
  const hash = await crypto.subtle.digest('SHA-256', input);
  const bytes = new Uint8Array(hash);
  return Array.from(bytes)
    .map((value) => value.toString(16).padStart(2, '0'))
    .join('');
}

function buildCpuOracleFromRgba(
  rgba: Uint8ClampedArray,
  sourceWidth: number,
  sourceHeight: number,
  paddedWidth: number,
  paddedHeight: number
): Float32Array {
  const out = new Float32Array(3 * paddedWidth * paddedHeight);
  const plane = paddedWidth * paddedHeight;

  for (let y = 0; y < paddedHeight; y += 1) {
    const srcY = Math.min(sourceHeight - 1, Math.floor(((y + 0.5) / paddedHeight) * sourceHeight));
    for (let x = 0; x < paddedWidth; x += 1) {
      const srcX = Math.min(sourceWidth - 1, Math.floor(((x + 0.5) / paddedWidth) * sourceWidth));
      const srcBase = (srcY * sourceWidth + srcX) * 4;
      const dst = y * paddedWidth + x;
      out[dst] = rgba[srcBase + 2];
      out[plane + dst] = rgba[srcBase + 1];
      out[plane * 2 + dst] = rgba[srcBase];
    }
  }

  return out;
}

function parseDetectionRow(values: Float32Array, offset: number): DetectionRow {
  return [
    values[offset + 0],
    values[offset + 1],
    values[offset + 2],
    values[offset + 3],
    values[offset + 4],
    values[offset + 5],
    values[offset + 6],
    values[offset + 7],
    values[offset + 8],
    values[offset + 9],
    values[offset + 10],
    values[offset + 11],
    values[offset + 12],
    values[offset + 13],
    values[offset + 14]
  ];
}

function mean(values: number[]): number {
  return values.length > 0 ? values.reduce((acc, value) => acc + value, 0) / values.length : 0;
}

function meanAbsoluteDelta(a: number[], b: number[]): number {
  if (a.length !== b.length || a.length === 0) {
    return Number.POSITIVE_INFINITY;
  }

  let sum = 0;
  for (let i = 0; i < a.length; i += 1) {
    sum += Math.abs(a[i] - b[i]);
  }
  return sum / a.length;
}

export class YuNetCapabilityLab {
  private readonly config: YuNetConfig;
  private readonly guard: GpuGuard;

  private readonly canvas: HTMLCanvasElement;
  private adapter: GPUAdapter | null = null;
  private device: GPUDevice | null = null;
  private ortDevice: GPUDevice | null = null;
  private context: GPUCanvasContext | null = null;
  private format: GPUTextureFormat | null = null;

  private mode: RuntimeMode = 'diagnostic';
  private reports: PipelineStageReport[] = [];

  private sourceBitmap: ImageBitmap | null = null;
  private sourceFixtureName: string | null = null;
  private sourcePixels: Uint8ClampedArray | null = null;
  private sourceTexture: GPUTexture | null = null;
  private sourceBinding: IngestResult | null = null;
  private preprocessResult: PreprocessResult | null = null;
  private ortPreprocessResult: PreprocessResult | null = null;

  private ortHandle: OrtHandle | null = null;
  private ortSessionSharedDevice = false;
  private ortSessionInitializationNote: string | null = null;
  private ortDeviceErrorLog: string[] = [];
  private ortDeviceErrorListenerAttached = false;
  private rawHeads: YuNetRawHeads | null = null;
  private rawHeadContract: YuNetRawHeadContract | null = null;
  private rawHeadsGpu: YuNetRawHeadGpu | null = null;
  private lastGpuDecodeNms: GpuDecodeNmsResult | null = null;
  private lastDetections: DetectionRow[] = [];

  public constructor(canvas: HTMLCanvasElement, config: Partial<YuNetConfig> = {}) {
    this.canvas = canvas;
    this.config = {
      ...DEFAULT_YUNET_CONFIG,
      ...config,
      strides: DEFAULT_YUNET_CONFIG.strides
    };
    this.guard = new GpuGuard();
  }

  public async initialize(): Promise<void> {
    if (!navigator.gpu) {
      throw new Error('WebGPU is unavailable in this browser.');
    }

    this.adapter = await navigator.gpu.requestAdapter();
    if (!this.adapter) {
      throw new Error('Unable to acquire a WebGPU adapter.');
    }

    this.device = await this.adapter.requestDevice();
    this.context = this.canvas.getContext('webgpu') as GPUCanvasContext | null;
    if (!this.context) {
      throw new Error('Unable to acquire WebGPU canvas context.');
    }

    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.canvas.width = 640;
    this.canvas.height = 480;
    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: 'opaque'
    });

    this.device.addEventListener('uncapturederror', (event) => {
      console.error('Uncaptured WebGPU error:', event.error);
    });
  }

  public setMode(mode: RuntimeMode): void {
    this.mode = mode;
    this.guard.setMode(mode);
  }

  public getMode(): RuntimeMode {
    return this.mode;
  }

  public getReports(): PipelineStageReport[] {
    return [...this.reports];
  }

  public clearReports(): void {
    this.reports = [];
  }

  public getGuardCounters(): GuardCounters {
    return this.guard.cloneCounters();
  }

  private requireDevice(): GPUDevice {
    if (!this.device) {
      throw new Error('WebGPU device is not initialized.');
    }
    return this.device;
  }

  private requireOrtDevice(): GPUDevice {
    if (!this.ortDevice) {
      throw new Error('ORT WebGPU device is not initialized.');
    }
    return this.ortDevice;
  }

  private isSharedOrtDevice(): boolean {
    return Boolean(this.device && this.ortDevice && this.device === this.ortDevice);
  }

  private async ensureInferencePreprocess(includeReadbackSample: boolean): Promise<PreprocessResult> {
    if (this.isSharedOrtDevice()) {
      return this.ensurePreprocess(includeReadbackSample);
    }
    return this.ensureOrtPreprocess(includeReadbackSample);
  }

  private invalidateDerivedState(): void {
    if (this.preprocessResult) {
      this.preprocessResult.outputBuffer.destroy();
      this.preprocessResult = null;
    }
    if (this.ortPreprocessResult) {
      this.ortPreprocessResult.outputBuffer.destroy();
      this.ortPreprocessResult = null;
    }

    disposeTensorMap(this.rawHeadsGpu);
    this.rawHeadsGpu = null;
    disposeDecodeNmsResult(this.lastGpuDecodeNms);
    this.lastGpuDecodeNms = null;
    this.rawHeads = null;
    this.rawHeadContract = null;
    this.lastDetections = [];
  }

  private pushReport(report: PipelineStageReport): PipelineStageReport {
    this.reports.push(report);
    return report;
  }

  public async runStage01WebGpuDevice(): Promise<PipelineStageReport> {
    const report = createStageReport({
      stageId: '01_webgpu_device',
      pass: Boolean(this.adapter && this.device && this.context),
      gpuCapable: Boolean(this.adapter && this.device),
      usedCpu: false,
      failureReason: this.adapter && this.device && this.context ? undefined : 'WebGPU adapter/device/context unavailable.',
      metrics: {
        preferredFormat: this.format ?? 'none'
      }
    });
    return this.pushReport(report);
  }

  public async runStage02ModelSourceIntegrity(): Promise<PipelineStageReport> {
    try {
      const manifest = await loadLockedSourceManifest(LOCKFILE_PUBLIC_PATH);

      const modelResponse = await fetch(`/assets/models/${manifest.yunetModel.filename}`, { cache: 'no-store' });
      let modelSha: string | undefined;
      let modelPresent = false;

      if (modelResponse.ok) {
        modelPresent = true;
        const bytes = await modelResponse.arrayBuffer();
        modelSha = await sha256Hex(bytes);
      }

      let fixtureCountPresent = 0;
      for (const fixture of manifest.fixtures) {
        const fixtureResponse = await fetch(`/assets/fixtures/${fixture.filename}`, { cache: 'no-store' });
        if (fixtureResponse.ok) {
          fixtureCountPresent += 1;
        }
      }

      const integrity: SourceIntegrityResult = {
        modelPresent,
        fixtureCountPresent,
        fixtureCountExpected: manifest.fixtures.length,
        modelSha256: modelSha,
        sourceRevision: manifest.opencvZoo.commit
      };

      const modelHashMatches = modelSha ? modelSha === manifest.yunetModel.sha256 : false;
      const pass =
        integrity.modelPresent &&
        integrity.fixtureCountPresent === integrity.fixtureCountExpected &&
        modelHashMatches;

      return this.pushReport(
        createStageReport({
          stageId: '02_model_source_integrity',
          pass,
          gpuCapable: true,
          usedCpu: true,
          failureReason: pass ? undefined : 'Missing assets, fixture mismatch, or model checksum mismatch.',
          metrics: {
            modelPresent: integrity.modelPresent,
            fixtureCountPresent: integrity.fixtureCountPresent,
            fixtureCountExpected: integrity.fixtureCountExpected,
            modelSha256: integrity.modelSha256 ?? 'none',
            expectedModelSha256: manifest.yunetModel.sha256,
            sourceRevision: integrity.sourceRevision
          }
        })
      );
    } catch (error: unknown) {
      return this.pushReport(
        createStageReport({
          stageId: '02_model_source_integrity',
          pass: false,
          gpuCapable: false,
          usedCpu: true,
          failureReason: error instanceof Error ? error.message : String(error)
        })
      );
    }
  }

  private async ensureSourceFixture(fixture = 'largest_selfie.jpg'): Promise<void> {
    const device = this.requireDevice();

    if (this.sourceBinding && this.sourceTexture && this.sourceBitmap && this.sourceFixtureName === fixture) {
      return;
    }

    this.sourceBitmap?.close();
    this.sourceBitmap = await loadFixtureImageBitmap(fixture);
    this.sourceFixtureName = fixture;

    if (this.sourceTexture) {
      this.sourceTexture.destroy();
      this.sourceTexture = null;
    }

    this.sourceBinding = createTextureFromImageBitmap(device, this.sourceBitmap);
    this.sourceTexture = this.sourceBinding.texture;

    const canvas = document.createElement('canvas');
    canvas.width = this.sourceBinding.width;
    canvas.height = this.sourceBinding.height;
    const context = canvas.getContext('2d');
    if (!context) {
      throw new Error('2D context unavailable for fixture CPU oracle extraction.');
    }

    context.drawImage(this.sourceBitmap, 0, 0);
    this.sourcePixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
    this.invalidateDerivedState();
  }

  private async capturePreprocessReadback(device: GPUDevice, result: PreprocessResult): Promise<Float32Array> {
    const byteLength = result.nchwElementCount * 4;
    const readbackBuffer = device.createBuffer({
      size: byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });

    const copy = device.createCommandEncoder({ label: 'yunet-preprocess-readback-cache-copy' });
    copy.copyBufferToBuffer(result.outputBuffer, 0, readbackBuffer, 0, byteLength);
    device.queue.submit([copy.finish()]);

    const sample = await readbackFloatBuffer(readbackBuffer, result.nchwElementCount, this.guard);
    readbackBuffer.destroy();
    return sample;
  }

  private async readbackBufferStats(
    device: GPUDevice,
    buffer: GPUBuffer,
    elementCount: number,
    maxElements = 8192
  ): Promise<{ min: number; max: number; mean: number; sampled: number }> {
    const sampled = Math.max(1, Math.min(elementCount, maxElements));
    const byteLength = sampled * 4;
    const readback = device.createBuffer({
      size: byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });

    const copy = device.createCommandEncoder({ label: 'yunet-debug-readback-stats' });
    copy.copyBufferToBuffer(buffer, 0, readback, 0, byteLength);
    device.queue.submit([copy.finish()]);

    this.guard.markBufferMapRead();
    await readback.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    readback.destroy();

    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    let sum = 0;
    for (let i = 0; i < values.length; i += 1) {
      const value = values[i];
      min = Math.min(min, value);
      max = Math.max(max, value);
      sum += value;
    }

    return {
      min,
      max,
      mean: sum / Math.max(1, values.length),
      sampled
    };
  }

  public async runStage03IngestGpuTexture(fixture = 'largest_selfie.jpg'): Promise<PipelineStageReport> {
    try {
      await this.ensureSourceFixture(fixture);
      if (!this.sourceBinding) {
        throw new Error('Source binding unavailable after ingest.');
      }
      return this.pushReport(createIngestReport(this.sourceBinding));
    } catch (error: unknown) {
      return this.pushReport(
        createStageReport({
          stageId: '03_ingest_gpu_texture',
          pass: false,
          gpuCapable: false,
          usedCpu: false,
          failureReason: error instanceof Error ? error.message : String(error)
        })
      );
    }
  }

  private async ensurePreprocess(includeReadbackSample: boolean): Promise<PreprocessResult> {
    const device = this.requireDevice();
    if (!this.sourceTexture || !this.sourceBinding) {
      await this.ensureSourceFixture();
    }

    if (!this.sourceTexture || !this.sourceBinding) {
      throw new Error('Source texture unavailable for preprocess stage.');
    }

    if (this.preprocessResult) {
      if (includeReadbackSample && !this.preprocessResult.readbackSample) {
        this.preprocessResult.readbackSample = await this.capturePreprocessReadback(device, this.preprocessResult);
      }
      return this.preprocessResult;
    }

    this.preprocessResult = await runGpuPreprocess(
      device,
      this.sourceTexture,
      this.sourceBinding.width,
      this.sourceBinding.height,
      this.guard,
      includeReadbackSample,
      this.config.inputWidth,
      this.config.inputHeight
    );

    disposeTensorMap(this.rawHeadsGpu);
    this.rawHeadsGpu = null;
    disposeDecodeNmsResult(this.lastGpuDecodeNms);
    this.lastGpuDecodeNms = null;
    this.rawHeads = null;
    this.rawHeadContract = null;
    this.lastDetections = [];
    return this.preprocessResult;
  }

  private async ensureOrtPreprocess(includeReadbackSample: boolean): Promise<PreprocessResult> {
    const device = this.requireOrtDevice();
    if (!this.sourceBitmap) {
      await this.ensureSourceFixture();
    }
    if (!this.sourceBitmap) {
      throw new Error('Source bitmap unavailable for ORT preprocess stage.');
    }

    if (this.ortPreprocessResult) {
      if (includeReadbackSample && !this.ortPreprocessResult.readbackSample) {
        this.ortPreprocessResult.readbackSample = await this.capturePreprocessReadback(device, this.ortPreprocessResult);
      }
      return this.ortPreprocessResult;
    }

    const ortSourceBinding = createTextureFromImageBitmap(device, this.sourceBitmap);
    try {
      this.ortPreprocessResult = await runGpuPreprocess(
        device,
        ortSourceBinding.texture,
        ortSourceBinding.width,
        ortSourceBinding.height,
        this.guard,
        includeReadbackSample,
        this.config.inputWidth,
        this.config.inputHeight
      );

      // runGpuPreprocess submits work asynchronously when no readback is requested.
      // Keep the temporary source texture alive until submitted commands have completed.
      await device.queue.onSubmittedWorkDone();
    } finally {
      ortSourceBinding.texture.destroy();
    }

    disposeTensorMap(this.rawHeadsGpu);
    this.rawHeadsGpu = null;
    disposeDecodeNmsResult(this.lastGpuDecodeNms);
    this.lastGpuDecodeNms = null;
    this.rawHeadContract = null;
    this.lastDetections = [];
    return this.ortPreprocessResult;
  }

  public async runStage04PreprocessPad32(): Promise<PipelineStageReport> {
    try {
      const preprocess = await this.ensurePreprocess(false);
      const report = createPreprocessReport(preprocess, false);
      return this.pushReport(report);
    } catch (error: unknown) {
      return this.pushReport(
        createStageReport({
          stageId: '04_preprocess_pad32',
          pass: false,
          gpuCapable: false,
          usedCpu: false,
          failureReason: error instanceof Error ? error.message : String(error)
        })
      );
    }
  }

  public async runStage05PreprocessTensorLayout(): Promise<PipelineStageReport> {
    try {
      const preprocess = await this.ensurePreprocess(true);
      if (!this.sourcePixels || !preprocess.readbackSample || !this.sourceBinding) {
        throw new Error('Missing preprocess readback sample or source pixels for oracle comparison.');
      }

      const oracle = buildCpuOracleFromRgba(
        this.sourcePixels,
        this.sourceBinding.width,
        this.sourceBinding.height,
        preprocess.paddedWidth,
        preprocess.paddedHeight
      );

      let maxAbsError = 0;
      let meanAbsError = 0;
      let gpuMin = Number.POSITIVE_INFINITY;
      let gpuMax = Number.NEGATIVE_INFINITY;
      let gpuMean = 0;
      for (let i = 0; i < oracle.length; i += 1) {
        const sampleValue = preprocess.readbackSample[i];
        gpuMin = Math.min(gpuMin, sampleValue);
        gpuMax = Math.max(gpuMax, sampleValue);
        gpuMean += sampleValue;
        const delta = Math.abs(sampleValue - oracle[i]);
        maxAbsError = Math.max(maxAbsError, delta);
        meanAbsError += delta;
      }
      meanAbsError /= Math.max(1, oracle.length);
      gpuMean /= Math.max(1, oracle.length);

      return this.pushReport(
        createStageReport({
          stageId: '05_preprocess_tensor_layout',
          pass: maxAbsError < 1.5 && meanAbsError < 0.2,
          gpuCapable: true,
          usedCpu: true,
          failureReason: maxAbsError < 1.5 && meanAbsError < 0.2 ? undefined : 'GPU tensor layout mismatch against CPU oracle.',
          metrics: {
            maxAbsError,
            meanAbsError,
            gpuMin,
            gpuMax,
            gpuMean,
            elementCount: oracle.length
          }
        })
      );
    } catch (error: unknown) {
      return this.pushReport(
        createStageReport({
          stageId: '05_preprocess_tensor_layout',
          pass: false,
          gpuCapable: false,
          usedCpu: true,
          failureReason: error instanceof Error ? error.message : String(error)
        })
      );
    }
  }

  private async ensureSession(): Promise<OrtHandle> {
    if (!this.ortHandle) {
      const sharedDevice = this.requireDevice();
      this.ortSessionInitializationNote = null;

      try {
        this.ortHandle = await createYuNetSessionWebGpu(MODEL_PUBLIC_PATH, sharedDevice);
        this.ortDevice = this.ortHandle.ort?.env?.webgpu?.device ?? sharedDevice;
      } catch (error: unknown) {
        this.ortSessionInitializationNote =
          error instanceof Error ? `Shared-device session failed; using ORT-managed device. ${error.message}` : String(error);
        this.ortHandle = await createYuNetSessionWebGpu(MODEL_PUBLIC_PATH);
        this.ortDevice = this.ortHandle.ort?.env?.webgpu?.device ?? null;
      }

      this.ortSessionSharedDevice = this.isSharedOrtDevice();
      if (this.ortDevice && !this.ortDeviceErrorListenerAttached) {
        this.ortDevice.addEventListener('uncapturederror', (event) => {
          const message = event.error?.message ?? String(event.error);
          this.ortDeviceErrorLog.push(message);
          if (this.ortDeviceErrorLog.length > 10) {
            this.ortDeviceErrorLog.shift();
          }
          console.error('ORT device uncaptured error:', event.error);
        });
        this.ortDeviceErrorListenerAttached = true;
      }
    }
    return this.ortHandle;
  }

  public async runStage06OrtWebGpuOnly(): Promise<PipelineStageReport> {
    try {
      const handle = await this.ensureSession();
      const pass = handle.executionProvider === 'webgpu';

      return this.pushReport(
        createStageReport({
          stageId: '06_ort_webgpu_only',
          pass,
          gpuCapable: pass,
          usedCpu: false,
          failureReason: pass ? undefined : 'Inference session did not report webgpu execution provider.',
          metrics: {
            executionProvider: handle.executionProvider,
            inputCount: handle.session.inputNames?.length ?? 0,
            outputCount: handle.session.outputNames?.length ?? 0,
            sharedDevice: this.ortSessionSharedDevice,
            note: this.ortSessionInitializationNote ?? 'none',
            recentOrtErrors: this.ortDeviceErrorLog.join(' | ') || 'none'
          }
        })
      );
    } catch (error: unknown) {
      return this.pushReport(
        createStageReport({
          stageId: '06_ort_webgpu_only',
          pass: false,
          gpuCapable: false,
          usedCpu: false,
          failureReason: error instanceof Error ? error.message : String(error)
        })
      );
    }
  }

  private async ensureRawHeadsCpu(): Promise<void> {
    if (this.rawHeads && this.rawHeadContract) {
      return;
    }

    await this.ensureSession();
    const preprocess = await this.ensurePreprocess(true);

    if (!preprocess.readbackSample) {
      throw new Error('Preprocess readback sample is required for ORT input in this lab implementation.');
    }

    this.guard.markCpuTensorMaterialization();

    if (!this.ortHandle) {
      throw new Error('ORT session handle missing.');
    }

    const result = await runYuNetRawInference(
      this.ortHandle,
      preprocess.readbackSample,
      [1, 3, preprocess.paddedHeight, preprocess.paddedWidth]
    );

    this.rawHeads = result.raw;
    this.rawHeadContract = result.contract;
  }

  private async ensureRawHeadsGpu(): Promise<void> {
    if (this.rawHeadsGpu && this.rawHeadContract) {
      return;
    }

    await this.ensureSession();
    const preprocess = await this.ensureInferencePreprocess(false);

    if (!this.ortHandle) {
      throw new Error('ORT session handle missing.');
    }

    disposeTensorMap(this.rawHeadsGpu);
    this.rawHeadsGpu = null;

    const result = await runYuNetRawInferenceGpu(
      this.ortHandle,
      preprocess.outputBuffer,
      [1, 3, preprocess.paddedHeight, preprocess.paddedWidth],
      this.requireOrtDevice()
    );

    this.rawHeadsGpu = result.raw;
    this.rawHeadContract = result.contract;

    if (!result.allGpu) {
      throw new Error(
        `YuNet raw heads are not fully GPU-resident: ${Object.entries(result.locations)
          .map(([name, location]) => `${name}:${location}`)
          .join(', ')}`
      );
    }
  }

  public async runStage07RawHeadContract(): Promise<PipelineStageReport> {
    try {
      const handle = await this.ensureSession();
      const outputNames = Array.isArray(handle.session.outputNames) ? [...handle.session.outputNames] : [];
      const outputMetadata = handle.session.outputMetadata;
      const metadataByName = new Map<string, { type: string; shape: ReadonlyArray<number | string> }>();

      if (Array.isArray(outputMetadata)) {
        for (const meta of outputMetadata) {
          if (meta?.name) {
            metadataByName.set(String(meta.name), {
              type: String(meta.type ?? 'unknown'),
              shape: Array.isArray(meta.shape) ? [...meta.shape] : []
            });
          }
        }
      } else if (outputMetadata && typeof outputMetadata === 'object') {
        for (const [name, meta] of Object.entries(outputMetadata as Record<string, any>)) {
          metadataByName.set(name, {
            type: String(meta?.type ?? 'unknown'),
            shape: Array.isArray(meta?.shape) ? [...meta.shape] : []
          });
        }
      }

      const contract: YuNetRawHeadContract = {
        names: outputNames,
        dtypes: {},
        shapes: {}
      };

      for (const name of outputNames) {
        const meta = metadataByName.get(name);
        contract.dtypes[name] = meta?.type ?? 'unknown';
        contract.shapes[name] = meta?.shape ? [...meta.shape].map((value) => (typeof value === 'number' ? value : -1)) : [];
      }

      const pass = isExpectedRawHeadContract(contract);
      const allFloat32 = outputNames.every((name) => contract.dtypes[name] === 'float32');
      const lastDimContract = YUNET_OUTPUT_NAMES.every((name) => {
        const shape = contract.shapes[name];
        if (!shape || shape.length !== 3) {
          return false;
        }
        const last = shape[2];
        if (name.startsWith('cls_') || name.startsWith('obj_')) {
          return last === 1;
        }
        if (name.startsWith('bbox_')) {
          return last === 4;
        }
        if (name.startsWith('kps_')) {
          return last === 10;
        }
        return false;
      });

      return this.pushReport(
        createStageReport({
          stageId: '07_raw_head_contract',
          pass: pass && allFloat32 && lastDimContract,
          gpuCapable: pass,
          usedCpu: false,
          failureReason: pass && allFloat32 && lastDimContract ? undefined : 'Unexpected YuNet output head contract.',
          metrics: {
            outputNames: contract.names.join(','),
            allFloat32,
            lastDimContract
          }
        })
      );
    } catch (error: unknown) {
      return this.pushReport(
        createStageReport({
          stageId: '07_raw_head_contract',
          pass: false,
          gpuCapable: false,
          usedCpu: true,
          failureReason: error instanceof Error ? error.message : String(error)
        })
      );
    }
  }

  public async runStage08ScoreDecode(): Promise<PipelineStageReport> {
    try {
      const sampleCount = 4096;
      const cls = new Float32Array(sampleCount);
      const obj = new Float32Array(sampleCount);
      for (let i = 0; i < sampleCount; i += 1) {
        cls[i] = ((i * 37) % 1000) / 1000;
        obj[i] = ((i * 73 + 17) % 1000) / 1000;
      }
      if (cls.length === 0 || obj.length === 0) {
        throw new Error('Synthetic score inputs are empty.');
      }

      this.guard.markBufferMapRead();
      const gpu = await decodeScoresGpu(this.requireDevice(), cls, obj);

      let maxAbsError = 0;
      for (let i = 0; i < cls.length; i += 1) {
        const expected = decodeScoreCpu(cls[i], obj[i]);
        maxAbsError = Math.max(maxAbsError, Math.abs(gpu[i] - expected));
      }

      return this.pushReport(
        createStageReport({
          stageId: '08_score_decode',
          pass: maxAbsError < 1e-5,
          gpuCapable: true,
          usedCpu: true,
          failureReason: maxAbsError < 1e-5 ? undefined : 'GPU score decode mismatch against CPU reference.',
          metrics: {
            sampleCount: cls.length,
            maxAbsError
          }
        })
      );
    } catch (error: unknown) {
      return this.pushReport(
        createStageReport({
          stageId: '08_score_decode',
          pass: false,
          gpuCapable: false,
          usedCpu: true,
          failureReason: error instanceof Error ? error.message : String(error)
        })
      );
    }
  }

  public async runStage09BboxLandmarkDecode(): Promise<PipelineStageReport> {
    try {
      const metas: DecodeCandidateMeta[] = [
        { col: 0, row: 0, stride: 8 },
        { col: 1, row: 2, stride: 8 },
        { col: 3, row: 1, stride: 16 }
      ];
      const bbox = new Float32Array([
        0.4,
        0.5,
        0.1,
        -0.1,
        0.6,
        0.3,
        -0.05,
        0.2,
        0.25,
        0.75,
        0.5,
        0.0
      ]);
      const kps = new Float32Array([
        0.2,
        0.1,
        0.3,
        0.1,
        0.25,
        0.2,
        0.18,
        0.3,
        0.28,
        0.3,
        0.4,
        0.2,
        0.5,
        0.2,
        0.45,
        0.4,
        0.35,
        0.5,
        0.55,
        0.5,
        0.1,
        0.2,
        0.2,
        0.2,
        0.15,
        0.4,
        0.08,
        0.5,
        0.22,
        0.5
      ]);

      const cpu = decodeBboxAndLandmarksCpu(bbox, kps, metas);
      this.guard.markBufferMapRead();
      const gpu = await decodeBboxAndLandmarksGpu(this.requireDevice(), bbox, kps, metas);

      let maxAbsError = 0;
      for (let i = 0; i < cpu.length; i += 1) {
        const base = i * 14;
        const expected = [cpu[i].x, cpu[i].y, cpu[i].w, cpu[i].h, ...cpu[i].landmarks];
        for (let j = 0; j < expected.length; j += 1) {
          maxAbsError = Math.max(maxAbsError, Math.abs(expected[j] - gpu[base + j]));
        }
      }

      return this.pushReport(
        createStageReport({
          stageId: '09_bbox_landmark_decode',
          pass: maxAbsError < 1e-4,
          gpuCapable: true,
          usedCpu: true,
          failureReason: maxAbsError < 1e-4 ? undefined : 'GPU bbox/landmark decode mismatch against CPU reference.',
          metrics: {
            sampleCount: metas.length,
            maxAbsError
          }
        })
      );
    } catch (error: unknown) {
      return this.pushReport(
        createStageReport({
          stageId: '09_bbox_landmark_decode',
          pass: false,
          gpuCapable: false,
          usedCpu: true,
          failureReason: error instanceof Error ? error.message : String(error)
        })
      );
    }
  }

  public async runStage10Nms(): Promise<PipelineStageReport> {
    try {
      const device = this.requireDevice();
      const samples: DetectionRow[] = [
        [10, 10, 40, 40, 18, 20, 32, 20, 25, 30, 19, 40, 31, 40, 0.91],
        [12, 11, 39, 40, 20, 20, 33, 21, 26, 31, 20, 41, 32, 41, 0.88],
        [140, 88, 44, 44, 150, 98, 170, 99, 160, 109, 151, 120, 171, 121, 0.86]
      ];

      const cpuResult = nmsCpu(samples, this.config.nmsThreshold, this.config.topK);

      const rowBuffer = createDetectionRowBuffer(device, samples);
      const nmsResult = await runGpuNms(device, rowBuffer, samples.length, this.config.nmsThreshold, this.config.topK);
      const gatheredRowsBuffer = await gatherSelectedRowsGpu(
        device,
        rowBuffer,
        nmsResult.selectedIndicesBuffer,
        nmsResult.selectedCountBuffer,
        this.config.topK
      );

      this.guard.markBufferMapRead();
      const countValues = await readbackU32(device, nmsResult.selectedCountBuffer);
      const keptCount = Number(countValues[0] ?? 0);

      this.guard.markBufferMapRead();
      const flat = await readbackDetections(device, gatheredRowsBuffer, keptCount);
      const gpuRows: DetectionRow[] = [];
      for (let i = 0; i < keptCount; i += 1) {
        gpuRows.push(parseDetectionRow(flat, i * DETECTION_ROW_FLOATS));
      }

      let meanIou = 0;
      let meanScoreDelta = 0;
      const pairCount = Math.min(cpuResult.length, gpuRows.length);
      if (pairCount > 0) {
        for (let i = 0; i < pairCount; i += 1) {
          meanIou += iouForRows(cpuResult[i], gpuRows[i]);
          meanScoreDelta += Math.abs(cpuResult[i][14] - gpuRows[i][14]);
        }
        meanIou /= pairCount;
        meanScoreDelta /= pairCount;
      }

      const pass = cpuResult.length === gpuRows.length && meanIou > 0.999 && meanScoreDelta < 1e-6;

      rowBuffer.destroy();
      nmsResult.suppressedBuffer.destroy();
      nmsResult.selectedIndicesBuffer.destroy();
      nmsResult.selectedCountBuffer.destroy();
      gatheredRowsBuffer.destroy();

      return this.pushReport(
        createStageReport({
          stageId: '10_nms',
          pass,
          gpuCapable: true,
          usedCpu: true,
          failureReason: pass ? undefined : 'GPU NMS does not match CPU NMS oracle.',
          metrics: {
            cpuKeptCount: cpuResult.length,
            gpuKeptCount: gpuRows.length,
            sampleCount: samples.length,
            nmsThreshold: this.config.nmsThreshold,
            meanIoU: meanIou,
            meanScoreDelta
          }
        })
      );
    } catch (error: unknown) {
      return this.pushReport(
        createStageReport({
          stageId: '10_nms',
          pass: false,
          gpuCapable: false,
          usedCpu: true,
          failureReason: error instanceof Error ? error.message : String(error)
        })
      );
    }
  }

  public async runStage11EndToEnd(): Promise<PipelineStageReport> {
    try {
      await this.ensureRawHeadsGpu();
      if (!this.rawHeadsGpu) {
        throw new Error('Raw heads unavailable for GPU end-to-end decode.');
      }

      disposeDecodeNmsResult(this.lastGpuDecodeNms);
      this.lastGpuDecodeNms = await decodeAndNmsAllHeadsGpu(this.requireOrtDevice(), this.rawHeadsGpu, this.config);

      let finalCount = -1;
      let usedCpu = false;
      let maxCandidateScore = -1;
      let ortPreprocessMax = -1;
      let ortPreprocessMean = -1;
      let rawCls8Min = Number.NaN;
      let rawCls8Max = Number.NaN;
      let rawObj8Min = Number.NaN;
      let rawObj8Max = Number.NaN;
      if (this.mode === 'diagnostic') {
        const ortPreprocess = await this.ensureInferencePreprocess(true);
        if (ortPreprocess.readbackSample) {
          let sum = 0;
          for (let i = 0; i < ortPreprocess.readbackSample.length; i += 1) {
            const value = ortPreprocess.readbackSample[i];
            ortPreprocessMax = Math.max(ortPreprocessMax, value);
            sum += value;
          }
          ortPreprocessMean = sum / Math.max(1, ortPreprocess.readbackSample.length);
        }

        if (this.rawHeadsGpu?.cls_8?.gpuBuffer && this.rawHeadsGpu?.obj_8?.gpuBuffer) {
          const cls8Dims = Array.isArray(this.rawHeadsGpu.cls_8.dims) ? this.rawHeadsGpu.cls_8.dims : [];
          const obj8Dims = Array.isArray(this.rawHeadsGpu.obj_8.dims) ? this.rawHeadsGpu.obj_8.dims : [];
          const cls8Count = cls8Dims.length > 0 ? cls8Dims.reduce((acc: number, value: number) => acc * value, 1) : 6400;
          const obj8Count = obj8Dims.length > 0 ? obj8Dims.reduce((acc: number, value: number) => acc * value, 1) : 6400;
          const cls8Stats = await this.readbackBufferStats(this.requireOrtDevice(), this.rawHeadsGpu.cls_8.gpuBuffer, cls8Count);
          const obj8Stats = await this.readbackBufferStats(this.requireOrtDevice(), this.rawHeadsGpu.obj_8.gpuBuffer, obj8Count);
          rawCls8Min = cls8Stats.min;
          rawCls8Max = cls8Stats.max;
          rawObj8Min = obj8Stats.min;
          rawObj8Max = obj8Stats.max;
        }

        this.guard.markBufferMapRead();
        const countValues = await readbackU32(this.requireOrtDevice(), this.lastGpuDecodeNms.selectedCountBuffer);
        finalCount = Number(countValues[0] ?? 0);
        usedCpu = true;

        this.guard.markBufferMapRead();
        const flatCandidates = await readbackDetections(
          this.requireOrtDevice(),
          this.lastGpuDecodeNms.candidateBuffer,
          this.lastGpuDecodeNms.totalCandidates
        );
        for (let i = 0; i < this.lastGpuDecodeNms.totalCandidates; i += 1) {
          const score = flatCandidates[i * DETECTION_ROW_FLOATS + 14];
          maxCandidateScore = Math.max(maxCandidateScore, score);
        }
      }

      const pass = this.mode === 'production' ? true : finalCount > 0;
      return this.pushReport(
        createStageReport({
          stageId: '11_end_to_end_gpu_pipeline',
          pass,
          gpuCapable: true,
          usedCpu,
          failureReason: pass ? undefined : 'No detections generated from fixture input after GPU decode + NMS.',
          metrics: {
            totalCandidates: this.lastGpuDecodeNms.totalCandidates,
            finalCount,
            maxCandidateScore,
            ortPreprocessMax,
            ortPreprocessMean,
            rawCls8Min,
            rawCls8Max,
            rawObj8Min,
            rawObj8Max,
            sharedDevice: this.ortSessionSharedDevice,
            recentOrtErrors: this.ortDeviceErrorLog.join(' | ') || 'none',
            mode: this.mode,
            scoreThreshold: this.config.scoreThreshold
          }
        })
      );
    } catch (error: unknown) {
      return this.pushReport(
        createStageReport({
          stageId: '11_end_to_end_gpu_pipeline',
          pass: false,
          gpuCapable: false,
          usedCpu: true,
          failureReason: error instanceof Error ? error.message : String(error)
        })
      );
    }
  }

  public async runStage12ReferenceParity(fixture = 'largest_selfie.jpg'): Promise<PipelineStageReport> {
    try {
      if (!this.lastGpuDecodeNms) {
        await this.runStage11EndToEnd();
      }
      if (!this.lastGpuDecodeNms) {
        throw new Error('GPU decode + NMS buffers unavailable for reference parity.');
      }

      this.guard.markBufferMapRead();
      const countValues = await readbackU32(this.requireOrtDevice(), this.lastGpuDecodeNms.selectedCountBuffer);
      const finalCount = Number(countValues[0] ?? 0);

      this.guard.markBufferMapRead();
      const flat = await readbackDetections(this.requireOrtDevice(), this.lastGpuDecodeNms.finalDetectionsBuffer, finalCount);
      this.lastDetections = [];
      for (let i = 0; i < finalCount; i += 1) {
        this.lastDetections.push(parseDetectionRow(flat, i * DETECTION_ROW_FLOATS));
      }

      const response = await fetch(REFERENCE_DETECTIONS_PUBLIC_PATH, { cache: 'no-store' });
      if (!response.ok) {
        throw new Error('Reference detections JSON is unavailable. Run `npm run generate:reference` after fetching assets.');
      }

      const payload = (await response.json()) as {
        fixtures: Record<string, { detections: number[][] }>;
      };

      const expectedRows = payload.fixtures?.[fixture]?.detections;
      if (!expectedRows || !Array.isArray(expectedRows)) {
        throw new Error(`Reference detections missing for fixture: ${fixture}`);
      }

      const expected = expectedRows.map((row) => row as DetectionRow);
      const actual = this.lastDetections;

      const ious: number[] = [];
      const landmarkErrors: number[] = [];
      const scoreDeltas: number[] = [];

      const pairings: Array<{ actualIndex: number; expectedIndex: number; iou: number }> = [];
      for (let a = 0; a < actual.length; a += 1) {
        for (let e = 0; e < expected.length; e += 1) {
          pairings.push({
            actualIndex: a,
            expectedIndex: e,
            iou: iouForRows(actual[a], expected[e])
          });
        }
      }
      pairings.sort((left, right) => right.iou - left.iou);

      const matchedActual = new Set<number>();
      const matchedExpected = new Set<number>();
      const iouMatchThreshold = 0.2;

      for (const pairing of pairings) {
        if (pairing.iou < iouMatchThreshold) {
          break;
        }
        if (matchedActual.has(pairing.actualIndex) || matchedExpected.has(pairing.expectedIndex)) {
          continue;
        }
        matchedActual.add(pairing.actualIndex);
        matchedExpected.add(pairing.expectedIndex);
        ious.push(pairing.iou);

        const det = actual[pairing.actualIndex];
        const ref = expected[pairing.expectedIndex];
        for (let k = 4; k < 14; k += 1) {
          landmarkErrors.push(Math.abs(det[k] - ref[k]));
        }
        scoreDeltas.push(Math.abs(det[14] - ref[14]));
      }

      const unmatchedExpected = Math.max(0, expected.length - matchedExpected.size);
      const unmatchedActual = Math.max(0, actual.length - matchedActual.size);
      const countDelta = Math.abs(expected.length - actual.length);

      const metrics: ReferenceParityMetrics = {
        fixture,
        expectedCount: expected.length,
        actualCount: actual.length,
        meanIoU: mean(ious),
        maxLandmarkErrorPx: landmarkErrors.length ? Math.max(...landmarkErrors) : Number.POSITIVE_INFINITY,
        maxScoreAbsError: scoreDeltas.length ? Math.max(...scoreDeltas) : Number.POSITIVE_INFINITY
      };

      const pass =
        countDelta <= 2 &&
        Number.isFinite(metrics.meanIoU) &&
        metrics.meanIoU >= 0.9 &&
        metrics.maxLandmarkErrorPx <= 8 &&
        metrics.maxScoreAbsError <= 0.1;

      return this.pushReport(
        createStageReport({
          stageId: '12_reference_model_parity',
          pass,
          gpuCapable: true,
          usedCpu: true,
          failureReason: pass ? undefined : 'Reference parity outside configured tolerances.',
          metrics: {
            ...metrics,
            matchedCount: matchedActual.size,
            unmatchedExpected,
            unmatchedActual,
            iouMatchThreshold
          }
        })
      );
    } catch (error: unknown) {
      return this.pushReport(
        createStageReport({
          stageId: '12_reference_model_parity',
          pass: false,
          gpuCapable: false,
          usedCpu: true,
          failureReason: error instanceof Error ? error.message : String(error)
        })
      );
    }
  }

  public async runStage13ProductionNoCpuHops(): Promise<PipelineStageReport> {
    const previousMode = this.mode;

    try {
      this.setMode('production');
      this.guard.resetCounters();

      await this.runStage03IngestGpuTexture();
      await this.runStage04PreprocessPad32();
      await this.runStage06OrtWebGpuOnly();
      const stage11 = await this.runStage11EndToEnd();
      if (!stage11.pass) {
        throw new Error(stage11.failureReason ?? 'Stage 11 failed in production mode.');
      }

      const counters = this.guard.cloneCounters();
      const pass =
        counters.textureReadbacks === 0 &&
        counters.bufferMapReads === 0 &&
        counters.cpuTensorMaterializations === 0;

      return this.pushReport(
        createStageReport({
          stageId: '13_production_no_cpu_hops',
          pass,
          gpuCapable: pass,
          usedCpu: !pass,
          failureReason: pass
            ? undefined
            : `CPU/GPU policy violated: mapReads=${counters.bufferMapReads}, cpuTensor=${counters.cpuTensorMaterializations}`,
          metrics: {
            textureReadbacks: counters.textureReadbacks,
            bufferMapReads: counters.bufferMapReads,
            cpuTensorMaterializations: counters.cpuTensorMaterializations
          }
        })
      );
    } catch (error: unknown) {
      return this.pushReport(
        createStageReport({
          stageId: '13_production_no_cpu_hops',
          pass: false,
          gpuCapable: false,
          usedCpu: true,
          failureReason: error instanceof Error ? error.message : String(error)
        })
      );
    } finally {
      this.setMode(previousMode);
    }
  }

  public async runStage14CapabilityReport(): Promise<{ report: PipelineStageReport; payload: Record<string, unknown> }> {
    const allReports = this.getReports();
    const failing = allReports.filter((entry) => !entry.pass).map((entry) => entry.stageId);
    const gpuMissing = allReports.filter((entry) => !entry.gpuCapable).map((entry) => entry.stageId);

    const payload = {
      generatedAt: new Date().toISOString(),
      mode: this.mode,
      totalStages: allReports.length,
      failingStages: failing,
      gpuMissingStages: gpuMissing,
      reports: allReports
    };

    const report = this.pushReport(
      createStageReport({
        stageId: '14_capability_report',
        pass: true,
        gpuCapable: true,
        usedCpu: false,
        metrics: {
          totalStages: allReports.length,
          failingCount: failing.length,
          gpuMissingCount: gpuMissing.length
        }
      })
    );

    return { report, payload };
  }

  public getLatestDetections(): DetectionRow[] {
    return [...this.lastDetections];
  }

  public getConfig(): YuNetConfig {
    return { ...this.config, strides: [...this.config.strides] as [8, 16, 32] };
  }

  public runCpuPreprocessOraclePad32(): PipelineStageReport {
    if (!this.sourcePixels || !this.sourceBinding) {
      return this.pushReport(
        createStageReport({
          stageId: 'oracle_preprocess',
          pass: false,
          gpuCapable: false,
          usedCpu: true,
          failureReason: 'Source pixels unavailable. Run ingest first.'
        })
      );
    }

    const padded = computePaddedShape(this.sourceBinding.width, this.sourceBinding.height);
    const oracle = buildCpuOracleFromRgba(
      this.sourcePixels,
      this.sourceBinding.width,
      this.sourceBinding.height,
      padded.paddedWidth,
      padded.paddedHeight
    );

    return this.pushReport(
      createStageReport({
        stageId: 'oracle_preprocess',
        pass: oracle.length > 0,
        gpuCapable: false,
        usedCpu: true,
        metrics: {
          elementCount: oracle.length
        }
      })
    );
  }

  public compareDetectionSets(a: DetectionRow[], b: DetectionRow[]): { meanIou: number; meanScoreDelta: number } {
    if (!a.length || !b.length) {
      return {
        meanIou: 0,
        meanScoreDelta: Number.POSITIVE_INFINITY
      };
    }

    const ious: number[] = [];
    const scoreDelta: number[] = [];

    for (let i = 0; i < Math.min(a.length, b.length); i += 1) {
      ious.push(iouForRows(a[i], b[i]));
      scoreDelta.push(Math.abs(a[i][14] - b[i][14]));
    }

    return {
      meanIou: mean(ious),
      meanScoreDelta: mean(scoreDelta)
    };
  }

  public compareFlatFloatArrays(actual: Float32Array, expected: Float32Array): { maxAbsError: number; meanAbsError: number } {
    if (actual.length !== expected.length) {
      return {
        maxAbsError: Number.POSITIVE_INFINITY,
        meanAbsError: Number.POSITIVE_INFINITY
      };
    }

    let maxAbsError = 0;
    let sumAbsError = 0;
    for (let i = 0; i < actual.length; i += 1) {
      const delta = Math.abs(actual[i] - expected[i]);
      maxAbsError = Math.max(maxAbsError, delta);
      sumAbsError += delta;
    }

    return {
      maxAbsError,
      meanAbsError: sumAbsError / Math.max(1, actual.length)
    };
  }

  public compareLandmarkSets(actual: number[], expected: number[]): number {
    return meanAbsoluteDelta(actual, expected);
  }
}
