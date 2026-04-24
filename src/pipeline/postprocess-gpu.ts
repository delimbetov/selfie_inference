import decodeHeadShader from '../shaders/decode-head.wgsl?raw';
import nmsSingleThreadShader from '../shaders/nms-single-thread.wgsl?raw';
import gatherSelectedShader from '../shaders/gather-selected.wgsl?raw';
import type { YuNetRawHeadGpu } from './ort-yunet';
import type { DetectionRow, YuNetConfig } from './types';

export const DETECTION_ROW_FLOATS = 15;

type DecodeHeadBuffers = {
  cls: GPUBuffer;
  obj: GPUBuffer;
  bbox: GPUBuffer;
  kps: GPUBuffer;
};

export type GpuDecodeNmsResult = {
  candidateBuffer: GPUBuffer;
  suppressedBuffer: GPUBuffer;
  selectedIndicesBuffer: GPUBuffer;
  selectedCountBuffer: GPUBuffer;
  finalDetectionsBuffer: GPUBuffer;
  totalCandidates: number;
  topK: number;
};

function cellsForStride(config: YuNetConfig, stride: 8 | 16 | 32): number {
  return Math.ceil(config.inputHeight / stride) * Math.ceil(config.inputWidth / stride);
}

function toDecodeHeadBuffers(raw: YuNetRawHeadGpu, stride: 8 | 16 | 32): DecodeHeadBuffers {
  if (stride === 8) {
    return {
      cls: raw.cls_8.gpuBuffer as GPUBuffer,
      obj: raw.obj_8.gpuBuffer as GPUBuffer,
      bbox: raw.bbox_8.gpuBuffer as GPUBuffer,
      kps: raw.kps_8.gpuBuffer as GPUBuffer
    };
  }

  if (stride === 16) {
    return {
      cls: raw.cls_16.gpuBuffer as GPUBuffer,
      obj: raw.obj_16.gpuBuffer as GPUBuffer,
      bbox: raw.bbox_16.gpuBuffer as GPUBuffer,
      kps: raw.kps_16.gpuBuffer as GPUBuffer
    };
  }

  return {
    cls: raw.cls_32.gpuBuffer as GPUBuffer,
    obj: raw.obj_32.gpuBuffer as GPUBuffer,
    bbox: raw.bbox_32.gpuBuffer as GPUBuffer,
    kps: raw.kps_32.gpuBuffer as GPUBuffer
  };
}

function createDecodeParams(
  cellCount: number,
  cols: number,
  stride: number,
  outputOffset: number,
  scoreThreshold: number
): ArrayBuffer {
  const bytes = new ArrayBuffer(32);
  const u32 = new Uint32Array(bytes);
  const f32 = new Float32Array(bytes);

  u32[0] = cellCount;
  u32[1] = cols;
  u32[2] = stride;
  u32[3] = outputOffset;
  f32[4] = scoreThreshold;

  return bytes;
}

function createNmsParams(totalCandidates: number, topK: number, iouThreshold: number): ArrayBuffer {
  const bytes = new ArrayBuffer(32);
  const u32 = new Uint32Array(bytes);
  const f32 = new Float32Array(bytes);

  u32[0] = totalCandidates;
  u32[1] = topK;
  u32[2] = DETECTION_ROW_FLOATS;
  f32[4] = iouThreshold;

  return bytes;
}

function createGatherParams(): ArrayBuffer {
  const bytes = new ArrayBuffer(16);
  const u32 = new Uint32Array(bytes);
  u32[0] = DETECTION_ROW_FLOATS;
  return bytes;
}

export function createDetectionRowBuffer(device: GPUDevice, rows: DetectionRow[]): GPUBuffer {
  const buffer = device.createBuffer({
    size: Math.max(4, rows.length * DETECTION_ROW_FLOATS * 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  });

  if (rows.length > 0) {
    const flat = new Float32Array(rows.length * DETECTION_ROW_FLOATS);
    for (let i = 0; i < rows.length; i += 1) {
      for (let j = 0; j < DETECTION_ROW_FLOATS; j += 1) {
        flat[i * DETECTION_ROW_FLOATS + j] = rows[i][j];
      }
    }
    device.queue.writeBuffer(buffer, 0, flat);
  }

  return buffer;
}

export async function runGpuNms(
  device: GPUDevice,
  rowBuffer: GPUBuffer,
  totalCandidates: number,
  nmsThreshold: number,
  topK: number
): Promise<{
  suppressedBuffer: GPUBuffer;
  selectedIndicesBuffer: GPUBuffer;
  selectedCountBuffer: GPUBuffer;
}> {
  const suppressedBuffer = device.createBuffer({
    size: Math.max(4, totalCandidates * 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  });

  const selectedIndicesBuffer = device.createBuffer({
    size: Math.max(4, topK * 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  });

  const selectedCountBuffer = device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  });

  device.queue.writeBuffer(selectedCountBuffer, 0, new Uint32Array([0]));

  const paramsBuffer = device.createBuffer({
    size: 32,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  });
  device.queue.writeBuffer(paramsBuffer, 0, createNmsParams(totalCandidates, topK, nmsThreshold));

  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: {
      module: device.createShaderModule({ code: nmsSingleThreadShader }),
      entryPoint: 'main'
    }
  });

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: rowBuffer } },
      { binding: 1, resource: { buffer: suppressedBuffer } },
      { binding: 2, resource: { buffer: selectedIndicesBuffer } },
      { binding: 3, resource: { buffer: selectedCountBuffer } },
      { binding: 4, resource: { buffer: paramsBuffer } }
    ]
  });

  const encoder = device.createCommandEncoder({ label: 'yunet-gpu-nms-encoder' });
  const pass = encoder.beginComputePass({ label: 'yunet-gpu-nms-pass' });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(1, 1, 1);
  pass.end();

  device.queue.submit([encoder.finish()]);
  paramsBuffer.destroy();

  return {
    suppressedBuffer,
    selectedIndicesBuffer,
    selectedCountBuffer
  };
}

export async function gatherSelectedRowsGpu(
  device: GPUDevice,
  rowBuffer: GPUBuffer,
  selectedIndicesBuffer: GPUBuffer,
  selectedCountBuffer: GPUBuffer,
  topK: number
): Promise<GPUBuffer> {
  const outRows = device.createBuffer({
    size: Math.max(4, topK * DETECTION_ROW_FLOATS * 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  });

  const paramsBuffer = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  });
  device.queue.writeBuffer(paramsBuffer, 0, createGatherParams());

  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: {
      module: device.createShaderModule({ code: gatherSelectedShader }),
      entryPoint: 'main'
    }
  });

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: rowBuffer } },
      { binding: 1, resource: { buffer: selectedIndicesBuffer } },
      { binding: 2, resource: { buffer: selectedCountBuffer } },
      { binding: 3, resource: { buffer: outRows } },
      { binding: 4, resource: { buffer: paramsBuffer } }
    ]
  });

  const encoder = device.createCommandEncoder({ label: 'yunet-gpu-gather-encoder' });
  const pass = encoder.beginComputePass({ label: 'yunet-gpu-gather-pass' });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(topK / 128), 1, 1);
  pass.end();

  device.queue.submit([encoder.finish()]);
  paramsBuffer.destroy();

  return outRows;
}

export async function decodeAndNmsAllHeadsGpu(
  device: GPUDevice,
  raw: YuNetRawHeadGpu,
  config: YuNetConfig
): Promise<GpuDecodeNmsResult> {
  const cells8 = cellsForStride(config, 8);
  const cells16 = cellsForStride(config, 16);
  const cells32 = cellsForStride(config, 32);
  const totalCandidates = cells8 + cells16 + cells32;

  const candidateBuffer = device.createBuffer({
    size: Math.max(4, totalCandidates * DETECTION_ROW_FLOATS * 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  });

  const decodePipeline = device.createComputePipeline({
    layout: 'auto',
    compute: {
      module: device.createShaderModule({ code: decodeHeadShader }),
      entryPoint: 'main'
    }
  });

  const encoder = device.createCommandEncoder({ label: 'yunet-gpu-decode-encoder' });
  const pass = encoder.beginComputePass({ label: 'yunet-gpu-decode-pass' });
  const paramsToDestroy: GPUBuffer[] = [];

  const strideConfigs: Array<{ stride: 8 | 16 | 32; cells: number; cols: number; offset: number }> = [
    { stride: 8, cells: cells8, cols: Math.ceil(config.inputWidth / 8), offset: 0 },
    { stride: 16, cells: cells16, cols: Math.ceil(config.inputWidth / 16), offset: cells8 },
    { stride: 32, cells: cells32, cols: Math.ceil(config.inputWidth / 32), offset: cells8 + cells16 }
  ];

  pass.setPipeline(decodePipeline);

  for (const entry of strideConfigs) {
    const buffers = toDecodeHeadBuffers(raw, entry.stride);
    const paramsBuffer = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
    paramsToDestroy.push(paramsBuffer);
    device.queue.writeBuffer(
      paramsBuffer,
      0,
      createDecodeParams(entry.cells, entry.cols, entry.stride, entry.offset, config.scoreThreshold)
    );

    const bindGroup = device.createBindGroup({
      layout: decodePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: buffers.cls } },
        { binding: 1, resource: { buffer: buffers.obj } },
        { binding: 2, resource: { buffer: buffers.bbox } },
        { binding: 3, resource: { buffer: buffers.kps } },
        { binding: 4, resource: { buffer: candidateBuffer } },
        { binding: 5, resource: { buffer: paramsBuffer } }
      ]
    });

    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(entry.cells / 128), 1, 1);
  }

  pass.end();
  device.queue.submit([encoder.finish()]);

  for (const buffer of paramsToDestroy) {
    buffer.destroy();
  }

  const nmsResult = await runGpuNms(device, candidateBuffer, totalCandidates, config.nmsThreshold, config.topK);
  const finalDetectionsBuffer = await gatherSelectedRowsGpu(
    device,
    candidateBuffer,
    nmsResult.selectedIndicesBuffer,
    nmsResult.selectedCountBuffer,
    config.topK
  );

  return {
    candidateBuffer,
    suppressedBuffer: nmsResult.suppressedBuffer,
    selectedIndicesBuffer: nmsResult.selectedIndicesBuffer,
    selectedCountBuffer: nmsResult.selectedCountBuffer,
    finalDetectionsBuffer,
    totalCandidates,
    topK: config.topK
  };
}

export async function readbackU32(device: GPUDevice, buffer: GPUBuffer): Promise<Uint32Array> {
  const readback = device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
  });

  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, readback, 0, 4);
  device.queue.submit([encoder.finish()]);

  await readback.mapAsync(GPUMapMode.READ);
  const values = new Uint32Array(readback.getMappedRange().slice(0));
  readback.unmap();
  readback.destroy();
  return values;
}

export async function readbackDetections(
  device: GPUDevice,
  buffer: GPUBuffer,
  rowCount: number
): Promise<Float32Array> {
  const byteLength = Math.max(4, rowCount * DETECTION_ROW_FLOATS * 4);
  const readback = device.createBuffer({
    size: byteLength,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
  });

  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, readback, 0, byteLength);
  device.queue.submit([encoder.finish()]);

  await readback.mapAsync(GPUMapMode.READ);
  const values = new Float32Array(readback.getMappedRange().slice(0));
  readback.unmap();
  readback.destroy();

  return values;
}

export function disposeDecodeNmsResult(result: GpuDecodeNmsResult | null): void {
  if (!result) {
    return;
  }

  result.candidateBuffer.destroy();
  result.suppressedBuffer.destroy();
  result.selectedIndicesBuffer.destroy();
  result.selectedCountBuffer.destroy();
  result.finalDetectionsBuffer.destroy();
}
