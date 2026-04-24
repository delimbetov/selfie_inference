export type RuntimeMode = 'production' | 'diagnostic';

export type BrowserMatrixTarget = 'chromium' | 'webkit' | 'unknown';

export type YuNetConfig = {
  inputWidth: number;
  inputHeight: number;
  scoreThreshold: number;
  nmsThreshold: number;
  topK: number;
  strides: [8, 16, 32];
};

export type DetectionRow = [
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number
];

export type PipelineStageReport = {
  stageId: string;
  pass: boolean;
  gpuCapable: boolean;
  usedCpu: boolean;
  failureReason?: string;
  metrics?: Record<string, number | string | boolean | null>;
  browser?: BrowserMatrixTarget;
  timestamp: string;
};

export type GuardCounters = {
  textureReadbacks: number;
  bufferMapReads: number;
  cpuTensorMaterializations: number;
};

export type SourceIntegrityResult = {
  modelPresent: boolean;
  fixtureCountPresent: number;
  fixtureCountExpected: number;
  modelSha256?: string;
  sourceRevision: string;
};

export type PreprocessResult = {
  sourceWidth: number;
  sourceHeight: number;
  paddedWidth: number;
  paddedHeight: number;
  nchwElementCount: number;
  outputBuffer: GPUBuffer;
  readbackSample?: Float32Array;
};

export type YuNetRawHeads = {
  cls_8: Float32Array;
  cls_16: Float32Array;
  cls_32: Float32Array;
  obj_8: Float32Array;
  obj_16: Float32Array;
  obj_32: Float32Array;
  bbox_8: Float32Array;
  bbox_16: Float32Array;
  bbox_32: Float32Array;
  kps_8: Float32Array;
  kps_16: Float32Array;
  kps_32: Float32Array;
};

export type YuNetRawHeadContract = {
  names: string[];
  shapes: Record<string, number[]>;
  dtypes: Record<string, string>;
};

export type ReferenceParityMetrics = {
  fixture: string;
  expectedCount: number;
  actualCount: number;
  meanIoU: number;
  maxLandmarkErrorPx: number;
  maxScoreAbsError: number;
};

export type DecodeCandidateMeta = {
  col: number;
  row: number;
  stride: number;
};
